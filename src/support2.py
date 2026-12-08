"""SUPPORT2: loading, stateless value rules, feature sets and the fixed data split.

Decisions implemented here (see FINDINGS_AND_DECISIONS.md):
  D-06/D-06c  feature availability at prediction time (study day 3) -> feature sets
  D-09/D-10   stratified 60/20/20 split + one fixed 5-fold assignment inside train
  D-15        stateless value rules (no fitting, identical for every row)
  D-16/D-21   column groups used by the preprocessing builder
Test labels are only returned when `allow_test=True` is passed explicitly (Q5e only).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src import config

TARGET = "hospdead"  # 1 = died in hospital (positive class)

# ---- column groups (D-16) -------------------------------------------------------------
# Labs whose missingness is a day-3 clinician decision -> imputation + missing indicator.
LABS = ["pafi", "alb", "bili", "crea", "bun", "wblc", "urine", "glucose", "ph"]
# Vital signs: zeros are set to NaN (D-15) and imputed WITHOUT an indicator.
VITALS = ["meanbp", "hrt", "resp"]
# Other numeric / binary predictors (at most 1 missing value each) -> imputation, no indicator.
OTHER_NUMERIC = ["age", "num.co", "hday", "scoma", "temp", "sod", "diabetes", "dementia"]
# 0/1 numeric columns: imputed but never scaled (D-21).
BINARY_NUMERIC = ["diabetes", "dementia"]
# Categorical predictors; only `race` has missing values (imputed with the mode, no extra level).
CATEGORICAL = ["sex", "race", "ca", "dzgroup"]

# Maintainer's "normal fill-in" values (hbiostat.org/data/repo/supportdesc), used only as an
# optional, stateless imputation choice compared in Q2 (D-16).
NORMAL_FILL = {"alb": 3.5, "pafi": 333.3, "bili": 1.01, "crea": 1.01,
               "bun": 6.51, "wblc": 9.0, "urine": 2502.0}

# Columns NOT available at prediction time (D-06); used only in the explicitly INVALID
# leakage demonstration of Q1d.
POST_T0_NUMERIC = ["slos", "charges", "totcst", "avtisst", "dnrday"]
POST_T0_CATEGORICAL = ["dnr"]


# Decision and reason for every raw column (D-06, D-06c), used by the Q1a audit table.
_MAIN = "keep (main)"
COLUMN_DECISIONS: dict[str, tuple[str, str]] = {
    "id": ("drop", "identifier"),
    "hospdead": ("target", "in-hospital death"),
    "death": ("drop", "other outcome (death by 1994)"),
    "d.time": ("drop", "follow-up time (post-outcome)"),
    "sfdm2": ("drop", "other outcome (month-2 disability)"),
    "slos": ("drop", "days entry->discharge (post-outcome)"),
    "charges": ("drop", "whole-stay charges (post-T0)"),
    "totcst": ("drop", "whole-stay cost (post-T0)"),
    "totmcst": ("drop", "whole-stay micro-cost (post-T0)"),
    "avtisst": ("drop", "TISS days 3-25 (post-T0)"),
    "aps": ("drop", "score from earlier model (maintainer)"),
    "sps": ("drop", "score from earlier model (maintainer)"),
    "surv2m": ("drop", "model survival estimate (maintainer)"),
    "surv6m": ("drop", "model survival estimate (maintainer)"),
    "prg2m": ("drop", "physician estimate (maintainer)"),
    "prg6m": ("drop", "physician estimate (maintainer)"),
    "dnr": ("drop", "DNR order, mostly after T0 (maintainer)"),
    "dnrday": ("drop", "day of DNR order, mostly after T0"),
    "adlsc": ("drop", "pre-imputed by data providers"),
    "dzclass": ("drop", "deterministic function of dzgroup"),
    "adls": ("drop", "surrogate interview; timing pattern (F-12)"),
    "edu": ("drop", "interview; timing pattern (F-12)"),
    "income": ("drop", "interview; timing pattern (F-12)"),
    "adlp": (_MAIN, "ADL patient, day 3; + missing indicator"),
    **{c: (_MAIN, "day-3 lab; + missing indicator") for c in LABS},
    **{c: (_MAIN, "day-3 vital; zero -> NaN, no indicator") for c in VITALS},
    "age": (_MAIN, "baseline"),
    "num.co": (_MAIN, "comorbidity count (chart)"),
    "hday": (_MAIN, "hospital day at study entry"),
    "scoma": (_MAIN, "day-3 coma score"),
    "temp": (_MAIN, "day-3 vital"),
    "sod": (_MAIN, "day-3 lab"),
    "diabetes": (_MAIN, "comorbidity (chart)"),
    "dementia": (_MAIN, "comorbidity (chart)"),
    "sex": (_MAIN, "baseline; sensitive"),
    "race": (_MAIN, "baseline; sensitive; NaN -> mode"),
    "ca": (_MAIN, "cancer status at entry"),
    "dzgroup": (_MAIN, "disease group at entry"),
}


@dataclass(frozen=True)
class FeatureSet:
    """Column roles consumed by src.preprocess.build_preprocessor."""
    name: str
    num_indicator: list[str]          # numeric: impute + missing indicator
    num_plain: list[str]              # numeric: impute, no indicator
    cat_mode: list[str]               # categorical: impute most frequent, one-hot
    cat_missing_level: list[str] = field(default_factory=list)  # categorical: NaN -> "missing"
    valid: bool = True                # False only for the deliberate leakage demonstration

    @property
    def columns(self) -> list[str]:
        return self.num_indicator + self.num_plain + self.cat_mode + self.cat_missing_level


FEATURE_SETS: dict[str, FeatureSet] = {
    # D-06c main set: 25 predictors
    "main": FeatureSet("main", LABS + ["adlp"], VITALS + OTHER_NUMERIC, CATEGORICAL),
    # Sensitivity analysis (descriptive only, D-06c)
    "conservative": FeatureSet("conservative", LABS, VITALS + OTHER_NUMERIC, CATEGORICAL),
    "liberal": FeatureSet("liberal", LABS + ["adlp", "adls", "edu"], VITALS + OTHER_NUMERIC,
                          CATEGORICAL, ["income"]),
    # INVALID: post-T0 / outcome-derived columns added (Q1d demonstration only)
    "INVALID_post_t0": FeatureSet("INVALID_post_t0", LABS + ["adlp"] + POST_T0_NUMERIC,
                                  VITALS + OTHER_NUMERIC, CATEGORICAL, POST_T0_CATEGORICAL,
                                  valid=False),
}


# ---- raw data and value rules -------------------------------------------------------------
def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw(verify: bool = True) -> pd.DataFrame:
    """Raw SUPPORT2 table (all rows, all columns), checksum-verified against MANIFEST.json."""
    if verify:
        expected = json.loads(config.MANIFEST.read_text())["support2"]["sha256"]
        actual = _sha256(config.SUPPORT2_CSV)
        if actual != expected:
            raise RuntimeError(f"support2.csv checksum mismatch: {actual} != {expected}")
    df = pd.read_csv(config.SUPPORT2_CSV)
    # Use plain object dtype for text columns (stable behaviour across pandas versions).
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return df


def apply_value_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """D-15: stateless rules fixed before modelling. Returns a copy and per-rule counts."""
    out = df.copy()
    counts: dict[str, int] = {}
    for c in VITALS:
        mask = out[c] == 0
        counts[f"{c}==0 -> NaN"] = int(mask.sum())
        out.loc[mask, c] = np.nan
    mask = out["alb"] > 7
    counts["alb>7 -> NaN"] = int(mask.sum())
    out.loc[mask, "alb"] = np.nan
    mask = out["glucose"] < 10
    counts["glucose<10 -> NaN"] = int(mask.sum())
    out.loc[mask, "glucose"] = np.nan
    return out, counts


# ---- split (D-09, D-10) ---------------------------------------------------------------------
def _compute_split(df: pd.DataFrame) -> dict:
    y = df[TARGET].to_numpy()
    idx = np.arange(len(df))
    dev, test = train_test_split(idx, test_size=0.20, stratify=y, random_state=config.SEED)
    train, val = train_test_split(dev, test_size=0.25, stratify=y[dev], random_state=config.SEED)
    train, val, test = np.sort(train), np.sort(val), np.sort(test)
    skf = StratifiedKFold(n_splits=config.N_CV_FOLDS, shuffle=True, random_state=config.SEED)
    fold = np.empty(len(train), dtype=int)
    for k, (_, held) in enumerate(skf.split(train, y[train])):
        fold[held] = k
    return {
        "seed": config.SEED,
        "raw_sha256": json.loads(config.MANIFEST.read_text())["support2"]["sha256"],
        "note": "Row positions in data/raw/support2.csv (0-based). cv_fold is aligned with 'train'.",
        "train": train.tolist(),
        "val": val.tolist(),
        "test": test.tolist(),
        "cv_fold": fold.tolist(),
        "train_ids": df["id"].to_numpy()[train].tolist(),
        "val_ids": df["id"].to_numpy()[val].tolist(),
        "test_ids": df["id"].to_numpy()[test].tolist(),
    }


def create_or_verify_split() -> dict:
    """Write the split once; on later calls recompute and require an exact match."""
    df = load_raw()
    split = _compute_split(df)
    path = config.SUPPORT2_SPLITS
    if path.exists():
        stored = json.loads(path.read_text())
        data_keys = [k for k in split if k != "note"]
        differing = [k for k in data_keys if stored.get(k) != split[k]]
        if differing:
            raise RuntimeError(f"Stored split differs from the recomputed one in {differing} "
                               "-- do not overwrite.")
        return stored
    tmp = path.with_suffix(".json.part")
    tmp.write_text(json.dumps(split) + "\n")
    tmp.replace(path)  # atomic
    return split


def _read_split() -> dict:
    """Stored split, checked against the pinned raw file it was built from."""
    if not config.SUPPORT2_SPLITS.exists():
        raise FileNotFoundError("Run `python -m scripts.q1b_split` first to create the split.")
    split = json.loads(config.SUPPORT2_SPLITS.read_text())
    expected = json.loads(config.MANIFEST.read_text())["support2"]["sha256"]
    if split["raw_sha256"] != expected:
        raise RuntimeError("Split file was built from a different support2.csv (checksum mismatch).")
    if len(split["cv_fold"]) != len(split["train"]):
        raise RuntimeError("cv_fold length does not match the training partition.")
    return split


def load_partition(part: str, feature_set: str = "main", allow_test: bool = False,
                   columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """X (selected feature columns, value rules applied) and y for 'train', 'val' or 'test'.

    `columns` overrides the feature set (used only for reference screens of excluded columns)."""
    if part not in ("train", "val", "test"):
        raise ValueError(part)
    if part == "test" and not allow_test:
        raise PermissionError("Test partition is locked until the final evaluation (Q5e).")
    fs = FEATURE_SETS[feature_set]
    split = _read_split()
    rows = split[part]
    df, _ = apply_value_rules(load_raw())
    sub = df.iloc[rows].reset_index(drop=True)
    if sub["id"].tolist() != split[f"{part}_ids"]:
        raise RuntimeError(f"Row ids of the {part} partition do not match the stored split.")
    cols = fs.columns if columns is None else list(columns)
    if TARGET in cols:
        raise ValueError("the target cannot be requested as a feature column")
    return sub[cols].copy(), sub[TARGET].astype(int).copy()


def cv_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    """The fixed 5-fold assignment as (fit_idx, held_idx) positions within the loaded train set."""
    fold = np.asarray(_read_split()["cv_fold"])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(config.N_CV_FOLDS)]
