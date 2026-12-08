"""Leakage-safe preprocessing (D-16, D-21). Everything that learns from data lives inside an sklearn
estimator, so `Pipeline`/`cross_validate` refit it on the training part of every fold.

Scaling (D-21): only continuous columns are standardised; all 0/1 columns (missing indicators,
binary comorbidities, one-hot dummies) stay 0/1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.support2 import BINARY_NUMERIC, NORMAL_FILL, FeatureSet


class NumericBlock(BaseEstimator, TransformerMixin):
    """Impute numeric columns (training medians, or given constants), optionally log1p some
    columns, optionally append missing-value indicators.

    fit() learns only the medians and which columns had missing values in the fitting data
    (same convention as SimpleImputer(add_indicator=True)).
    """

    def __init__(self, fill_constants: dict | None = None, add_indicator: bool = False,
                 log_cols: list[str] | None = None):
        self.fill_constants = fill_constants
        self.add_indicator = add_indicator
        self.log_cols = log_cols

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("NumericBlock expects a DataFrame (column names drive the behaviour).")
        X = X.astype(float)
        self.columns_ = list(X.columns)
        # log_cols is shared by all numeric blocks; each block transforms only its own columns.
        self.log_cols_ = [c for c in (self.log_cols or []) if c in self.columns_]
        medians = X.median()
        if medians.isna().any():
            raise ValueError(f"Column(s) entirely missing in fit data: {list(medians[medians.isna()].index)}")
        consts = self.fill_constants or {}
        self.fill_values_ = {c: float(consts.get(c, medians[c])) for c in self.columns_}
        self.indicator_cols_ = [c for c in self.columns_ if X[c].isna().any()] if self.add_indicator else []
        self.n_features_in_ = len(self.columns_)
        return self

    def transform(self, X):
        check_is_fitted(self, "columns_")
        if not isinstance(X, pd.DataFrame) or list(X.columns) != self.columns_:
            raise ValueError("NumericBlock.transform: columns differ from those seen in fit.")
        X = X.astype(float)
        out = X.fillna(self.fill_values_)
        for c in self.log_cols_:
            if (out[c] < 0).any():
                raise ValueError(f"log1p on negative values in {c}")
            out[c] = np.log1p(out[c])
        if self.indicator_cols_:
            ind = X[self.indicator_cols_].isna().astype(float)
            ind.columns = [f"missing_{c}" for c in self.indicator_cols_]
            out = pd.concat([out, ind], axis=1)
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_ + [f"missing_{c}" for c in self.indicator_cols_], dtype=object)


def build_preprocessor(fs: FeatureSet, *, imputation: str = "median", scale: bool = True,
                       log_cols: list[str] | None = None,
                       handle_unknown: str = "ignore") -> ColumnTransformer:
    """ColumnTransformer for a FeatureSet.

    imputation:     "median" (fitting-row medians) or "normal" (maintainer's normal fill-in
                    constants for the labs in NORMAL_FILL; medians elsewhere).
    scale:          StandardScaler on continuous columns only (D-21); needed for LR / kNN,
                    irrelevant for trees. Missing indicators and binary columns are never scaled.
    log_cols:       columns to log1p after imputation (representation option for Q2).
    handle_unknown: OneHotEncoder policy for categories unseen in the fitting rows; "ignore"
                    (all-zero block) everywhere except the Q1c demonstration of "error".
    """
    if imputation not in ("median", "normal"):
        raise ValueError(imputation)
    missing_log = set(log_cols or []) - set(fs.num_indicator + fs.num_plain)
    if missing_log:
        raise ValueError(f"log_cols not among the numeric columns of '{fs.name}': {missing_log}")
    if set(log_cols or []) & set(BINARY_NUMERIC):
        raise ValueError("log_cols must not contain binary columns")
    consts = NORMAL_FILL if imputation == "normal" else None

    def numeric(add_indicator: bool) -> Pipeline:
        steps = [("impute", NumericBlock(consts, add_indicator, log_cols))]
        if scale:
            # NumericBlock returns a DataFrame; scale every column except the missing_* indicators.
            steps.append(("scale", ColumnTransformer(
                [("z", StandardScaler(), make_column_selector(pattern=r"^(?!missing_)"))],
                remainder="passthrough", verbose_feature_names_out=False)))
        return Pipeline(steps)

    num_cont = [c for c in fs.num_plain if c not in BINARY_NUMERIC]
    num_bin = [c for c in fs.num_plain if c in BINARY_NUMERIC]
    if set(fs.num_indicator) & set(BINARY_NUMERIC):
        raise ValueError("binary columns are not expected in num_indicator")

    transformers = []
    if fs.num_indicator:
        transformers.append(("num_ind", numeric(True), fs.num_indicator))
    if num_cont:
        transformers.append(("num", numeric(False), num_cont))
    if num_bin:
        transformers.append(("bin", NumericBlock(None, False), num_bin))
    if fs.cat_mode:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False)),
        ]), fs.cat_mode))
    if fs.cat_missing_level:
        transformers.append(("cat_miss", Pipeline([
            ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
            ("onehot", OneHotEncoder(handle_unknown=handle_unknown, sparse_output=False)),
        ]), fs.cat_missing_level))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)
