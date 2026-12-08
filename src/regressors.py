"""Regression pipelines and search spaces for the EPA study (Q3b-Q3e, D-53).

Encoding / scaling by model family (everything is fitted on the fitting rows only):
  * continuous (year, displ, cylinders, gears): median imputation;
  * binary flags: passed through (no missing values);
  * make, VClass: one-hot, levels with < 50 fitting rows merged into one `infrequent' column, which
    also receives unseen levels (min_frequency = 50, handle_unknown = "infrequent_if_exist");
  * fuelType1, drive, trans_type, startStop: one-hot without merging, unseen level -> all zeros
    (handle_unknown = "ignore"); trans_type is first imputed with the fitting-row mode;
  * OLS (also the polynomial OLS of Q3c): drop = "first" in every one-hot block, so that the design
    matrix with intercept has full column rank; Ridge / Lasso / trees: drop = None, so that the penalty
    treats all levels symmetrically and no arbitrary reference level is singled out;
  * linear models (OLS, Ridge, Lasso): every encoded column standardised (StandardScaler) at the end;
    trees: no scaling (splits are invariant to monotone rescaling).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src import config
from src.epa import BINARY, CONTINUOUS

MIN_FREQ = 50
MERGED = ["make", "VClass"]                          # rare levels merged (D-53)
PLAIN = ["fuelType1", "drive", "startStop"]          # few levels, no merging
MODE_IMPUTED = ["trans_type"]                        # 2 missing values in scope

FAMILIES = ["dummy", "ols", "ridge", "lasso", "tree", "rf"]
FAMILY_LABEL = {"dummy": "Dummy (mean)", "ols": "OLS", "ridge": "Ridge", "lasso": "Lasso",
                "tree": "Decision tree", "rf": "Random forest"}
LINEAR = {"ols", "ridge", "lasso"}

RIDGE_ALPHAS = np.round(np.logspace(-3, 5, 33), 6)       # 0.25-decade steps
LASSO_ALPHAS = np.round(np.logspace(-3.5, 1, 19), 8)      # below ~2e-4: no convergence in 20,000 iterations
TREE_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, None]
TREE_LEAVES = [1, 5, 10, 20, 50]
RF_N_ESTIMATORS = 300
RF_DEPTHS = [12, 20, None]
RF_LEAVES = [1, 5, 20]
RF_MAX_FEATURES = [1.0, 0.33, "sqrt"]
LASSO_MAX_ITER = 20000


def grid(family: str) -> list[dict]:
    if family in ("dummy", "ols"):
        return [{}]
    if family == "ridge":
        return [{"alpha": float(a)} for a in RIDGE_ALPHAS]
    if family == "lasso":
        return [{"alpha": float(a)} for a in LASSO_ALPHAS]
    if family == "tree":
        return [{"max_depth": d, "min_samples_leaf": m} for d in TREE_DEPTHS for m in TREE_LEAVES]
    if family == "rf":
        return [{"max_depth": d, "min_samples_leaf": m, "max_features": f}
                for d in RF_DEPTHS for m in RF_LEAVES for f in RF_MAX_FEATURES]
    raise ValueError(family)


def _onehot(drop: str | None, merged: bool) -> OneHotEncoder:
    if merged:
        return OneHotEncoder(drop=drop, min_frequency=MIN_FREQ, handle_unknown="infrequent_if_exist",
                             sparse_output=False)
    return OneHotEncoder(drop=drop, handle_unknown="ignore", sparse_output=False)


def preprocessor(drop: str | None, scale: bool, poly_degree: int | None = None) -> Pipeline:
    """Column transformer (+ final StandardScaler for linear models).

    poly_degree: Q3c only -- continuous block becomes
    median imputation -> StandardScaler -> PolynomialFeatures(degree) -> (final StandardScaler)."""
    if poly_degree is None:
        cont = Pipeline([("impute", SimpleImputer(strategy="median"))])
    else:
        cont = Pipeline([("impute", SimpleImputer(strategy="median")), ("prescale", StandardScaler()),
                         ("poly", PolynomialFeatures(degree=poly_degree, include_bias=False))])
    ct = ColumnTransformer([
        ("continuous", cont, CONTINUOUS),
        ("binary", "passthrough", BINARY),
        ("merged", _onehot(drop, True), MERGED),
        ("plain", _onehot(drop, False), PLAIN),
        ("mode", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                           ("onehot", _onehot(drop, False))]), MODE_IMPUTED),
    ], verbose_feature_names_out=False)
    steps = [("columns", ct)]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline(steps)


def make_model(family: str, params: dict | None = None, poly_degree: int | None = None) -> Pipeline:
    p = dict(params or {})
    if family == "dummy":
        return Pipeline([("prep", preprocessor(None, False)), ("model", DummyRegressor(strategy="mean"))])
    if family == "ols":
        return Pipeline([("prep", preprocessor("first", True, poly_degree)), ("model", LinearRegression())])
    if family == "ridge":
        return Pipeline([("prep", preprocessor(None, True)), ("model", Ridge(**p))])
    if family == "lasso":
        return Pipeline([("prep", preprocessor(None, True)),
                         ("model", Lasso(max_iter=LASSO_MAX_ITER, precompute=True,   # Gram matrix: speed only
                                         random_state=config.SEED, **p))])
    if family == "tree":
        return Pipeline([("prep", preprocessor(None, False)),
                         ("model", DecisionTreeRegressor(random_state=config.SEED, **p))])
    if family == "rf":
        return Pipeline([("prep", preprocessor(None, False)),
                         ("model", RandomForestRegressor(n_estimators=RF_N_ESTIMATORS, n_jobs=-1,
                                                         random_state=config.SEED, **p))])
    raise ValueError(family)


def fit_counting_warnings(model: Pipeline, X, y) -> tuple[Pipeline, int]:
    """Fit and return the number of ConvergenceWarnings raised (Lasso / D-53 check)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    return model, sum(issubclass(w.category, ConvergenceWarning) for w in caught)


def describe(family: str, params: dict) -> str:
    if family in ("dummy", "ols"):
        return "--"
    if family in ("ridge", "lasso"):
        return f"alpha = {params['alpha']:g}"
    depth = "none" if params["max_depth"] is None else params["max_depth"]
    s = f"max_depth = {depth}, min_samples_leaf = {params['min_samples_leaf']}"
    if family == "rf":
        s += f", max_features = {params['max_features']}"
    return s


def regression_metrics(y, pred) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
            "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2))}
