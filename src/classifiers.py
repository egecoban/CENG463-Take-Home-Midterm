"""Q2 model families, grids, the Naive Bayes representation, threshold tools (D-35 ... D-38).

Every estimator here learns only in `fit`, so it is refit on the fitting rows of each CV fold.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src import config
from src.preprocess import build_preprocessor
from src.support2 import BINARY_NUMERIC, FEATURE_SETS, FeatureSet

MAIN = FEATURE_SETS["main"]
# D-36: continuous main-set columns with |skewness| > 2 after the value rules (label-free rule).
LOG_COLS = ["bili", "crea", "wblc", "glucose", "hday", "scoma"]
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


# ---- Naive Bayes on a discretised representation (D-35) ----------------------------------------
class BinnedCategoricalNB(ClassifierMixin, BaseEstimator):
    """CategoricalNB on codes learned from the fitting rows.

    Missing values follow the D-21 pipeline: columns that get a missing indicator there (labs,
    adlp) get their own "missing" code here; the other numeric columns (vital signs etc., D-15: no
    indicator, because zero vitals were partly recorded around death) are filled with the
    fitting-row median before binning. continuous columns: quantile cut points (n_bins bins,
    duplicates merged); binary columns: 0 / 1; categorical columns: sorted categories, NaN -> own
    code (race, D-35). Every column has one extra reserved code for values unseen during fitting;
    with Laplace smoothing such a code is slightly more likely under the smaller class (it adds
    about log(n_survived / n_died) ~ 1 nat towards death), so it is not neutral.
    """

    def __init__(self, n_bins: int = 8, alpha: float = 1.0, fit_prior: bool = True,
                 fs: FeatureSet = MAIN):
        self.n_bins = n_bins
        self.alpha = alpha
        self.fit_prior = fit_prior
        self.fs = fs

    def _spec(self):
        num = self.fs.num_indicator + self.fs.num_plain
        cont = [c for c in num if c not in BINARY_NUMERIC]
        binary = [c for c in num if c in BINARY_NUMERIC]
        return cont, binary, self.fs.cat_mode + self.fs.cat_missing_level

    def _filled(self, X: pd.DataFrame, c: str) -> np.ndarray:
        """Column as float; NaN filled with the fitting-row median unless it has its own code."""
        x = X[c].astype(float).to_numpy()
        if c not in self.fs.num_indicator:
            x = np.where(np.isnan(x), self.medians_[c], x)
        return x

    def _encode(self, X: pd.DataFrame) -> np.ndarray:
        cont, binary, cats = self._spec()
        out = []
        for c in cont:
            x = self._filled(X, c)
            e = self.edges_[c]
            code = np.searchsorted(e, x, side="right").astype(float)   # 0 .. len(e)
            code[np.isnan(x)] = len(e) + 1                              # missing
            out.append(code)
        for c in binary:
            x = self._filled(X, c)
            code = np.where(np.isnan(x), 2, x)
            code[~np.isin(code, [0, 1, 2])] = 3                         # unseen value
            out.append(code)
        for c in cats:
            levels = self.levels_[c]
            m = {v: i for i, v in enumerate(levels)}
            code = np.array([len(levels) if pd.isna(v) else m.get(v, len(levels) + 1)
                             for v in X[c]], dtype=float)
            out.append(code)
        return np.column_stack(out).astype(int)

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BinnedCategoricalNB expects a DataFrame")
        cont, binary, cats = self._spec()
        q = np.linspace(0, 1, self.n_bins + 1)[1:-1]
        self.medians_ = {c: float(np.nanmedian(X[c].astype(float))) for c in cont + binary
                         if c not in self.fs.num_indicator}
        self.edges_ = {c: np.unique(np.nanquantile(self._filled(X, c), q)) for c in cont}
        self.levels_ = {c: sorted(X[c].dropna().unique()) for c in cats}
        n_cat = ([len(self.edges_[c]) + 3 for c in cont]          # bins + missing + unseen
                 + [4 for _ in binary]                              # 0, 1, missing, unseen
                 + [len(self.levels_[c]) + 2 for c in cats])        # levels + missing + unseen
        self.nb_ = CategoricalNB(alpha=self.alpha, fit_prior=self.fit_prior,
                                 min_categories=np.array(n_cat)).fit(self._encode(X), y)
        self.classes_ = self.nb_.classes_
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "nb_")
        return self.nb_.predict_proba(self._encode(X))

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


# ---- training-only random oversampling (D-38, kNN) ------------------------------------------
class OversampledClassifier(ClassifierMixin, BaseEstimator):
    """Duplicate randomly drawn minority-class rows of the fitting data until the classes are
    balanced, then fit `estimator`. Prediction is unchanged (no resampling of new data)."""

    def __init__(self, estimator=None, random_state: int = config.SEED):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.default_rng(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        minority = classes[counts.argmin()]
        idx_min = np.where(y == minority)[0]
        extra = rng.choice(idx_min, size=counts.max() - counts.min(), replace=True)
        idx = np.concatenate([np.arange(len(y)), extra])
        Xr = X[idx] if isinstance(X, np.ndarray) else X.iloc[idx]
        self.estimator_ = clone(self.estimator).fit(Xr, y[idx])
        self.classes_ = self.estimator_.classes_
        self.n_added_ = len(extra)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return self.estimator_.predict(X)


# ---- model factories and grids (D-36) -------------------------------------------------------
def make_model(family: str, params: dict):
    p = dict(params)
    if family == "dummy":
        return DummyClassifier(strategy="most_frequent")
    if family == "lr":
        pre = build_preprocessor(MAIN, imputation=p["imputation"], log_cols=LOG_COLS if p["log"] else None)
        return Pipeline([("pre", pre), ("clf", LogisticRegression(
            C=p["C"], class_weight=p["class_weight"], max_iter=5000))])
    if family == "knn":
        pre = build_preprocessor(MAIN, imputation=p["imputation"], log_cols=LOG_COLS if p["log"] else None)
        knn = KNeighborsClassifier(n_neighbors=p["k"], weights=p["weights"])
        clf = OversampledClassifier(knn) if p.get("oversample") else knn
        return Pipeline([("pre", pre), ("clf", clf)])
    if family == "catnb":
        return BinnedCategoricalNB(n_bins=p["bins"], alpha=p["alpha"], fit_prior=p.get("fit_prior", True))
    if family == "gnb":
        pre = build_preprocessor(MAIN, log_cols=LOG_COLS if p["log"] else None)
        priors = [0.5, 0.5] if p.get("uniform_prior") else None
        return Pipeline([("pre", pre), ("clf", GaussianNB(var_smoothing=p["var_smoothing"], priors=priors))])
    raise ValueError(family)


def _product(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


GRIDS = {
    "dummy": [{}],
    "lr": _product(C=[float(c) for c in np.logspace(-3, 2, 11)], class_weight=[None, "balanced"],
                   imputation=["median", "normal"], log=[False, True]),
    "knn": _product(k=[5, 11, 21, 31, 51, 75, 101, 151], weights=["uniform", "distance"],
                    imputation=["median", "normal"], log=[False, True]),
    "catnb": _product(alpha=[0.01, 0.1, 0.5, 1.0, 2.0, 5.0], bins=[4, 6, 8, 10, 15]),
    "gnb": _product(var_smoothing=[1e-9, 1e-7, 1e-5, 1e-3, 1e-1], log=[False, True]),
}
FAMILY_LABEL = {"dummy": "Dummy (majority)", "lr": "Logistic regression", "knn": "k-NN",
                "catnb": "Categorical NB (binned)", "gnb": "Gaussian NB"}


def describe(family: str, params: dict) -> str:
    """Short human-readable configuration, e.g. 'C = 1, no class weight, normal-value imputation'."""
    p = params
    imp = {"median": "median imputation", "normal": "normal-value imputation"}
    prep = lambda: ", ".join(([imp[p["imputation"]]] if "imputation" in p else [])
                             + ["log of skewed columns" if p["log"] else "no log"])
    if family == "dummy":
        return "always predicts the majority class"
    if family == "lr":
        cw = "balanced class weights" if p["class_weight"] == "balanced" else "no class weights"
        return f"C = {p['C']:g}, {cw}, {prep()}"
    if family == "knn":
        return f"k = {p['k']}, {p['weights']} weights, {prep()}"
    if family == "catnb":
        return f"{p['bins']} quantile bins, alpha = {p['alpha']:g}"
    if family == "gnb":
        return f"var_smoothing = {p['var_smoothing']:g}, {prep()}"
    raise ValueError(family)


# ---- metrics and thresholds ------------------------------------------------------------------
def macro_f1_curve(y, p) -> np.ndarray:
    """Macro-F1 of the two classes for every threshold in THRESHOLDS (predict 1 if p >= t)."""
    y = np.asarray(y).astype(bool)
    pred = p[None, :] >= THRESHOLDS[:, None]
    tp = (pred & y).sum(1); fp = (pred & ~y).sum(1); fn = (~pred & y).sum(1); tn = (~pred & ~y).sum(1)
    f1_pos = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros(len(tp), float), where=(2 * tp + fp + fn) > 0)
    f1_neg = np.divide(2 * tn, 2 * tn + fn + fp, out=np.zeros(len(tn), float), where=(2 * tn + fn + fp) > 0)
    return (f1_pos + f1_neg) / 2


def best_threshold(y, p) -> tuple[float, float]:
    """Threshold maximising Macro-F1; ties broken by distance to 0.5."""
    f = macro_f1_curve(y, p)
    cand = np.where(np.isclose(f, f.max()))[0]
    i = cand[np.argmin(np.abs(THRESHOLDS[cand] - 0.5))]
    return float(THRESHOLDS[i]), float(f[i])
