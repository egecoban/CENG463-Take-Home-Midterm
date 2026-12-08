"""EPA Fuel Economy data for the regression study (Q3): loading, scope, features, grouped split.

D-48 target `comb08`; D-49 scope (liquid fuel only); D-50 leakage exclusions; D-51 predictors;
D-52 grouped split by make + baseModel (60 / 20 / 20 of rows, seed 463) with GroupKFold(5) in train.
Feature engineering here is stateless (row-wise, label-free); everything learned from data
(imputation, scaling, one-hot levels, rare-make merging) happens in the model pipelines.
"""
from __future__ import annotations

import json
import re
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config
from src.support2 import _sha256

TARGET = "comb08"
EPA_SPLITS = config.DATA_SPLITS / "epa_splits.json"

# ---- D-49 scope -----------------------------------------------------------------------------
LIQUID_FUELS = ["Regular Gasoline", "Midgrade Gasoline", "Premium Gasoline", "Diesel"]
EXCLUDED_ATV = ["EV", "FCV", "eFCV", "Plug-in Hybrid", "CNG", "Bifuel (CNG)", "Bifuel (LPG)"]

# ---- D-51 predictors ------------------------------------------------------------------------
CONTINUOUS = ["year", "displ", "cylinders", "gears"]
BINARY = ["turbo", "supercharger", "cvt", "is_hybrid", "is_ffv"]
CATEGORICAL = ["VClass", "drive", "fuelType1", "trans_type", "startStop"]
MAKE = "make"                       # one-hot with train-only rare-level merging (pipeline)
FEATURES = CONTINUOUS + BINARY + CATEGORICAL + [MAKE]
GROUP_COLS = ["make", "baseModel"]

# ---- D-50 / D-51 column decisions for the audit (every raw column appears once) -------------
SAME_TEST = ["city08", "city08U", "highway08", "highway08U", "comb08U", "UCity", "UHighway",
             "cityA08", "cityA08U", "highwayA08", "highwayA08U", "combA08", "combA08U", "UCityA",
             "UHighwayA"]
DERIVED_FROM_MPG = ["barrels08", "barrelsA08", "co2", "co2A", "co2TailpipeGpm", "co2TailpipeAGpm",
                    "fuelCost08", "fuelCostA08", "youSaveSpend", "feScore", "ghgScore", "ghgScoreA",
                    "guzzler"]
ELECTRIC = ["charge120", "charge240", "charge240b", "c240Dscr", "c240bDscr", "cityCD", "cityE",
            "cityUF", "combE", "combinedCD", "combinedUF", "highwayCD", "highwayE", "highwayUF",
            "range", "rangeCity", "rangeCityA", "rangeHwy", "rangeHwyA", "rangeA", "evMotor",
            "phevBlended", "phevCity", "phevHwy", "phevComb", "fuelType2"]
VOLUMES = ["pv2", "pv4", "hpv", "lv2", "lv4", "hlv"]
META = ["id", "engId", "createdOn", "modifiedOn", "mfrCode", "mpgData"]
TEXT = ["eng_dscr", "trans_dscr", "model", "baseModel"]
SOURCES = {"year": "year", "displ": "displ", "cylinders": "cylinders", "trany": "gears, cvt, trans_type",
           "tCharger": "turbo", "sCharger": "supercharger", "atvType": "is_hybrid, is_ffv (scope)",
           "fuelType": "scope only", "fuelType1": "fuelType1", "VClass": "VClass", "drive": "drive",
           "startStop": "startStop", "make": "make"}


def load_raw(verify: bool = True) -> pd.DataFrame:
    """All rows and columns of vehicles.csv, checksum-verified against MANIFEST.json."""
    if verify:
        expected = json.loads(config.MANIFEST.read_text())["epa_vehicles"]["sha256"]
        actual = _sha256(config.EPA_ZIP)
        if actual != expected:
            raise RuntimeError(f"EPA zip checksum mismatch: {actual} != {expected}")
    with zipfile.ZipFile(config.EPA_ZIP) as z, z.open("vehicles.csv") as f:
        df = pd.read_csv(f, low_memory=False)
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return df


def in_scope(df: pd.DataFrame) -> pd.Series:
    """D-49: only external energy source is liquid fuel (label-free rule)."""
    return df["fuelType1"].isin(LIQUID_FUELS) & ~df["atvType"].isin(EXCLUDED_ATV)


def _gears(trany) -> float:
    if pd.isna(trany) or "variable" in trany or "(AV" in trany:
        return np.nan                                   # CVT: no fixed gear count (flag `cvt`)
    m = re.search(r"(\d+)", trany)
    if m and "Doubled" in trany:                        # 1984-86 dual-range 4-speed: 4 x 2 ratios
        return 2.0 * float(m.group(1))
    return float(m.group(1)) if m else np.nan


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """D-51 predictors from raw columns; stateless and row-wise."""
    out = pd.DataFrame(index=df.index)
    out["year"] = df["year"].astype(float)
    out["displ"] = df["displ"].astype(float)
    out["cylinders"] = df["cylinders"].astype(float)
    out["gears"] = df["trany"].map(_gears)
    out["turbo"] = (df["tCharger"] == "T").astype(float)          # NaN = no turbocharger
    out["supercharger"] = (df["sCharger"] == "S").astype(float)   # NaN = no supercharger
    out["cvt"] = df["trany"].fillna("").str.contains(r"variable|\(AV").astype(float)
    out["is_hybrid"] = (df["atvType"] == "Hybrid").astype(float)  # NaN = conventional
    out["is_ffv"] = (df["atvType"] == "FFV").astype(float)        # diesel only via fuelType1
    out["VClass"] = df["VClass"].astype(object)
    out["drive"] = df["drive"].fillna("not_recorded").astype(object)
    out["fuelType1"] = df["fuelType1"].astype(object)
    out["trans_type"] = df["trany"].str.split().str[0].astype(object)   # Automatic / Manual
    out["startStop"] = df["startStop"].fillna("not_recorded").astype(object)
    out["make"] = df["make"].astype(object)
    return out


def scoped() -> pd.DataFrame:
    """In-scope rows with id, group key, engineered features and the target (raw row order)."""
    raw = load_raw()
    raw = raw[in_scope(raw)]
    out = engineer(raw)
    out.insert(0, "id", raw["id"].to_numpy())
    out.insert(1, "group", (raw["make"].astype(str) + " | " + raw["baseModel"].astype(str)).to_numpy())
    out[TARGET] = raw[TARGET].astype(float).to_numpy()
    return out.reset_index(drop=True)


# ---- D-52 grouped split ---------------------------------------------------------------------
def _compute_split(d: pd.DataFrame) -> dict:
    """Groups in a seeded random order, assigned to train until 60 % of rows, then validation
    until 80 %, then test (row shares close to 60 / 20 / 20; no group crosses partitions)."""
    rng = np.random.default_rng(config.SEED)
    groups = np.array(sorted(d["group"].unique()))
    rng.shuffle(groups)
    sizes = d.groupby("group").size().reindex(groups).to_numpy()
    cum = np.cumsum(sizes) / len(d)
    part_of = dict(zip(groups, np.where(cum <= 0.60, "train", np.where(cum <= 0.80, "val", "test"))))
    part = d["group"].map(part_of).to_numpy()
    idx = {p: np.where(part == p)[0] for p in ("train", "val", "test")}
    # unshuffled GroupKFold: deterministic, largest groups first -> balanced fold sizes (the
    # shuffled variant gave 4,859-6,997 rows per fold because of very large groups)
    gkf = GroupKFold(n_splits=config.N_CV_FOLDS)
    tr = d.iloc[idx["train"]]
    fold = np.empty(len(tr), dtype=int)
    for k, (_, held) in enumerate(gkf.split(tr, groups=tr["group"])):
        fold[held] = k
    return {"seed": config.SEED,
            "raw_sha256": json.loads(config.MANIFEST.read_text())["epa_vehicles"]["sha256"],
            "note": "Positions in the in-scope table (src.epa.scoped). cv_fold is aligned with 'train'.",
            **{p: idx[p].tolist() for p in idx},
            **{f"{p}_ids": d["id"].to_numpy()[idx[p]].tolist() for p in idx},
            "cv_fold": fold.tolist()}


def create_or_verify_split() -> dict:
    split = _compute_split(scoped())
    if EPA_SPLITS.exists():
        stored = json.loads(EPA_SPLITS.read_text())
        differing = [k for k in split if k != "note" and stored.get(k) != split[k]]
        if differing:
            raise RuntimeError(f"Stored EPA split differs in {differing} -- do not overwrite.")
        return stored
    tmp = EPA_SPLITS.with_suffix(".json.part")
    tmp.write_text(json.dumps(split) + "\n")
    tmp.replace(EPA_SPLITS)
    return split


def _read_split() -> dict:
    if not EPA_SPLITS.exists():
        raise FileNotFoundError("Run `python -m scripts.q3a_audit` first to create the EPA split.")
    split = json.loads(EPA_SPLITS.read_text())
    if split["raw_sha256"] != json.loads(config.MANIFEST.read_text())["epa_vehicles"]["sha256"]:
        raise RuntimeError("EPA split was built from a different raw file.")
    return split


def load_partition(part: str, allow_test: bool = False, with_group: bool = False):
    """X (D-51 features), y (`comb08`) and optionally the group key for 'train', 'val' or 'test'."""
    if part not in ("train", "val", "test"):
        raise ValueError(part)
    if part == "test" and not allow_test:
        raise PermissionError("EPA test partition is locked until the final Q3 evaluation.")
    split = _read_split()
    d = scoped().iloc[split[part]].reset_index(drop=True)
    if d["id"].tolist() != split[f"{part}_ids"]:
        raise RuntimeError(f"Row ids of the EPA {part} partition do not match the stored split.")
    X, y = d[FEATURES].copy(), d[TARGET].copy()
    return (X, y, d["group"].copy()) if with_group else (X, y)


def cv_splits() -> list[tuple[np.ndarray, np.ndarray]]:
    fold = np.asarray(_read_split()["cv_fold"])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(config.N_CV_FOLDS)]


def raw_partition(part: str, columns: list[str], allow_test: bool = False) -> pd.DataFrame:
    """Raw (descriptive) columns of a partition's vehicles, row-aligned with load_partition(part).
    Used only to identify vehicles in the residual analysis; same test lock as load_partition."""
    if part not in ("train", "val", "test"):
        raise ValueError(part)
    if part == "test" and not allow_test:
        raise PermissionError("EPA test partition is locked until the final Q3 evaluation.")
    split = _read_split()
    raw = load_raw()
    raw = raw[in_scope(raw)].reset_index(drop=True).iloc[split[part]].reset_index(drop=True)
    if raw["id"].tolist() != split[f"{part}_ids"]:
        raise RuntimeError(f"Row ids of the EPA {part} partition do not match the stored split.")
    return raw[columns].copy()
