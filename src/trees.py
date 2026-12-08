"""Tree-based classifiers for Q4 (SUPPORT2): single decision tree, random forest, AdaBoost and
gradient boosting, all on the main feature set (D-57).

Every model is a Pipeline: build_preprocessor(MAIN, imputation="median", scale=False) -> classifier.
Trees are invariant to monotone rescaling, so no scaling; the 10 numeric columns with missing values
keep their missing_* indicators (49 encoded columns). The preprocessor is refitted inside every fold.

Ensemble size (n_estimators) is not a grid axis of the fitted models: each forest / boosting run is
fitted once at the largest size and the smaller sizes are read off it (exact for the random forest:
its probability is the running mean of the first n trees; staged_predict_proba for boosting).
"""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.classifiers import MAIN
from src.config import SEED
from src.preprocess import build_preprocessor

FAMILIES = ["tree", "rf", "ada", "gb"]
FAMILY_LABEL = {"tree": "Decision tree", "rf": "Random forest", "ada": "AdaBoost",
                "gb": "Gradient boosting", "lr": "Logistic regression (Q2)"}


def _product(**axes):
    keys = list(axes)
    return [dict(zip(keys, v)) for v in itertools.product(*axes.values())]


# ---- grids (D-58) ------------------------------------------------------------------------------
TREE_DEPTHS = [2, 3, 4, 5, 6, 8, 10, 12, 15, None]
TREE_LEAVES = [1, 5, 10, 20, 40, 80]
TREE_ALPHAS = [0.0, 0.0002, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02]

RF_DEPTHS = [4, 6, 8, 10, 12, 16, None]
RF_MAX_FEATURES = ["sqrt", "log2", 0.3, 0.5, 1.0]          # 1.0 = all 49 columns = pure bagging
RF_LEAVES = [1, 5, 20]
RF_N_MAX = 500
RF_SELECT_N = [50, 100, 200, 300, 500]
RF_CURVE_N = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500]

ADA_DEPTHS = [1, 2]
GB_DEPTHS = [2, 3, 4]
ADA_RATES = [0.05, 0.1, 0.2, 0.5, 1.0]
GB_RATES = [0.01, 0.02, 0.05, 0.1, 0.2]
BOOST_N_MAX = 1000
BOOST_SELECT_N = [10, 25, 50, 100, 200, 300, 500, 750, 1000]
BOOST_CURVE_N = sorted(set(BOOST_SELECT_N) | {1, 2, 3, 5, 15, 20, 30, 40, 60, 75, 125, 150, 250,
                                              400, 600, 700, 800, 900})

# base configurations (everything except n_estimators) -> one fitted model per fold
BASE_GRIDS = {
    "tree": _product(criterion=["gini", "entropy"], max_depth=TREE_DEPTHS,
                     min_samples_leaf=TREE_LEAVES, ccp_alpha=TREE_ALPHAS),
    "rf": _product(max_depth=RF_DEPTHS, max_features=RF_MAX_FEATURES, min_samples_leaf=RF_LEAVES),
    "ada": _product(max_depth=ADA_DEPTHS, learning_rate=ADA_RATES),
    "gb": _product(max_depth=GB_DEPTHS, learning_rate=GB_RATES),
}
N_MAX = {"rf": RF_N_MAX, "ada": BOOST_N_MAX, "gb": BOOST_N_MAX}
CURVE_N = {"tree": [None], "rf": RF_CURVE_N, "ada": BOOST_CURVE_N, "gb": BOOST_CURVE_N}
SELECT_N = {"tree": [None], "rf": RF_SELECT_N, "ada": BOOST_SELECT_N, "gb": BOOST_SELECT_N}


def preprocessor():
    return build_preprocessor(MAIN, imputation="median", scale=False)


def make_classifier(family: str, params: dict, n_jobs: int = 1):
    """The bare estimator (no preprocessing). params may hold n_estimators; else N_MAX is used."""
    p = dict(params)
    if family == "tree":
        return DecisionTreeClassifier(criterion=p["criterion"], max_depth=p["max_depth"],
                                      min_samples_leaf=p["min_samples_leaf"], ccp_alpha=p["ccp_alpha"],
                                      random_state=SEED)
    n = p.get("n_estimators") or N_MAX[family]
    if family == "rf":
        return RandomForestClassifier(n_estimators=n, max_depth=p["max_depth"],
                                      max_features=p["max_features"],
                                      min_samples_leaf=p["min_samples_leaf"],
                                      random_state=SEED, n_jobs=n_jobs)
    if family == "ada":
        # sklearn >= 1.8: SAMME is the only algorithm (the `algorithm` argument no longer exists)
        return AdaBoostClassifier(DecisionTreeClassifier(max_depth=p["max_depth"], random_state=SEED),
                                  n_estimators=n, learning_rate=p["learning_rate"], random_state=SEED)
    if family == "gb":
        return GradientBoostingClassifier(n_estimators=n, learning_rate=p["learning_rate"],
                                          max_depth=p["max_depth"], random_state=SEED)
    raise ValueError(family)


def make_model(family: str, params: dict, n_jobs: int = 1) -> Pipeline:
    return Pipeline([("pre", preprocessor()), ("clf", make_classifier(family, params, n_jobs))])


def describe(family: str, params: dict) -> str:
    p = params
    d = lambda v: "unlimited" if v is None else str(v)
    if family == "tree":
        return (f"{p['criterion']}, max depth {d(p['max_depth'])}, min leaf {p['min_samples_leaf']}, "
                f"ccp alpha {p['ccp_alpha']:g}")
    if family == "rf":
        mf = p["max_features"]
        mf = f"{mf:g}" + (" (bagging)" if mf == 1.0 else "") if isinstance(mf, float) else mf
        return (f"{p['n_estimators']} trees, max depth {d(p['max_depth'])}, max features {mf}, "
                f"min leaf {p['min_samples_leaf']}")
    if family in ("ada", "gb"):
        return f"{p['n_estimators']} trees of depth {p['max_depth']}, learning rate {p['learning_rate']:g}"
    raise ValueError(family)


def staged_positive_proba(clf, Z, n_values) -> dict:
    """Positive-class probability after the first n members, for each n in n_values.

    Random forest: running mean of the per-tree probabilities, summed in the forest's own order
    (identical to a forest fitted with n trees and n_jobs=1, which draws the same first n seeds).
    Boosting: staged_predict_proba. Sizes beyond a boosting run that stopped early are omitted."""
    wanted = set(n_values)
    out = {}
    if isinstance(clf, RandomForestClassifier):
        Zf = np.asarray(Z, dtype=np.float32)
        acc = np.zeros((Zf.shape[0], 2))
        for i, t in enumerate(clf.estimators_, start=1):
            acc += t.predict_proba(Zf, check_input=False)
            if i in wanted:
                out[i] = (acc / i)[:, 1]
        return out
    for i, pr in enumerate(clf.staged_predict_proba(Z), start=1):
        if i in wanted:
            out[i] = pr[:, 1]
    return out


def per_tree_positive_proba(rf: RandomForestClassifier, Z) -> np.ndarray:
    """(n_trees, n_rows) matrix of every forest member's positive-class probability."""
    Zf = np.asarray(Z, dtype=np.float32)
    return np.stack([t.predict_proba(Zf, check_input=False)[:, 1] for t in rf.estimators_])
