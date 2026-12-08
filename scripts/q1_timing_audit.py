"""Timing audit of SUPPORT2 (training partition only): makes findings F-09, F-10 and F-12 final.

The prediction time is study day 3. This script checks two ways in which information from after
that time could reach the inputs (D-06c, D-15):

(F-09) zero vital signs: rows with meanbp, hrt or resp recorded as 0, their in-hospital death rate,
       and how many of them died at the earliest possible length of stay (slos = 3).
(F-10) missingness by source: missing rate among survivors vs deaths for the interview variables
       (adlp, adls, edu, income) and for laboratory values; among deaths, the share dying within
       slos <= 5 when the variable is missing vs observed.
(F-12) observed vs predicted missingness of the interview variables. A gradient-boosting model
       predicts "variable missing" from 23 baseline and day-3 physiological covariates only (8
       baseline / admission variables, 15 day-3 measurements; no outcome, no interview variables); out-of-fold predictions over the stored 5 folds of the training
       partition. Groups: survivors and deaths by length of stay (> 10, 6-10, <= 5 days). If
       missingness only reflected severity, observed - predicted would be about 0 in every group;
       a timing leak (interview not done because the patient died early) shows up as a positive
       excess concentrated in the early deaths.

Label use: hospdead and slos (a post-day-3 outcome) are used only to describe the training rows;
neither is a model input anywhere in the pipeline. The validation and test partitions are not read.
F-09 and F-10 use the values as recorded (raw file, before the D-15 value rules), because they
describe how the data were collected; the F-12 covariates are the training features after the D-15
value rules, i.e. as the models see them. Read only: the pinned raw file (checked against
MANIFEST.json) and the stored split; no pinned or locked file is written.

Outputs: results/tables/q1_timing_zero_vitals.{csv,tex}, q1_timing_missingness.{csv,tex},
         q1_timing_excess.{csv,tex}, q1_timing_excess_full.csv (unrounded);
         results/q1_timing_audit.json
Run:  python -m scripts.run_all --only q1_timing_audit
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config
from src.support2 import VITALS, cv_splits, load_partition, load_raw
from src.tables import save_json, save_table

from scripts.q1c_leakage_screen import encode_categories

INTERVIEW = ["adlp", "adls", "edu", "income"]
LABS_SHOWN = ["urine", "glucose", "bun", "alb", "bili", "pafi", "ph", "wblc", "crea"]
# F-12 covariates: 23 baseline and day-3 physiological covariates (8 baseline / admission:
# age, num.co, hday, diabetes, dementia, sex, dzgroup, ca; 15 day-3 measurements); no outcome, no
# interview variable (as in Entry 008).
SEVERITY_NUM = ["age", "num.co", "hday", "scoma", "meanbp", "wblc", "hrt", "resp", "temp", "pafi",
                "alb", "bili", "crea", "sod", "ph", "glucose", "bun", "urine", "diabetes", "dementia"]
SEVERITY_CAT = ["sex", "dzgroup", "ca"]
GROUPS = ["survived", "died slos>10", "died slos 6-10", "died slos<=5"]
GROUP_TEX = {"survived": "survived", "died slos>10": "died, slos $>$ 10",
             "died slos 6-10": "died, slos 6--10", "died slos<=5": r"died, slos $\leq$ 5"}
EARLY = 5  # "early death": slos <= 5 (study entry is day 0; the minimum slos among deaths is 3)


def train_rows() -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Training partition twice, row-aligned: after the D-15 value rules (`ruled`) and as recorded
    (`raw`), plus the outcome. Alignment is by the unique patient id."""
    cols = ["id", "slos"] + INTERVIEW + LABS_SHOWN + SEVERITY_NUM + SEVERITY_CAT
    cols = list(dict.fromkeys(cols))  # wblc etc. appear twice
    ruled, y = load_partition("train", columns=cols)
    raw = load_raw()
    if not raw["id"].is_unique:
        raise RuntimeError("patient id is not unique; row alignment would be unsafe")
    raw = raw.set_index("id").loc[ruled["id"].to_numpy()].reset_index()
    if not (raw["id"].to_numpy() == ruled["id"].to_numpy()).all():
        raise RuntimeError("raw and value-ruled training rows are not aligned")
    if not (raw["hospdead"].astype(int).to_numpy() == y.to_numpy()).all():
        raise RuntimeError("outcome of the raw rows differs from load_partition")
    return ruled, raw, y


def zero_vitals(raw: pd.DataFrame, y: pd.Series) -> tuple[pd.DataFrame, dict]:
    zero = raw[VITALS].eq(0).any(axis=1).to_numpy()
    dead = y.to_numpy() == 1
    slos = raw["slos"].to_numpy()
    s = {
        "n_train": len(y),
        "n_deaths": int(dead.sum()),
        "n_zero_vital_rows": int(zero.sum()),
        "zero_rows_per_vital": {v: int(raw[v].eq(0).sum()) for v in VITALS},
        "death_rate_zero": float(dead[zero].mean()),
        "death_rate_nonzero": float(dead[~zero].mean()),
        "zero_rows_died_slos_eq_3": int((zero & dead & (slos == 3)).sum()),
        "zero_rows_died_slos_le_5": int((zero & dead & (slos <= EARLY)).sum()),
        "deaths_slos_eq_3": int((dead & (slos == 3)).sum()),
        "min_slos_among_deaths": int(slos[dead].min()),
    }
    if s["min_slos_among_deaths"] != 3:  # the table text calls slos = 3 the earliest death
        raise RuntimeError(f"minimum slos among deaths is {s['min_slos_among_deaths']}, not 3")
    table = pd.DataFrame([  # Quantity: LaTeX (raw column); Value: object dtype keeps ints as ints
        {"Quantity": "training rows", "Value": s["n_train"]},
        {"Quantity": "rows with a zero vital sign (meanbp, hrt or resp = 0)",
         "Value": s["n_zero_vital_rows"]},
        {"Quantity": "in-hospital death rate, rows with a zero vital", "Value": s["death_rate_zero"]},
        {"Quantity": "in-hospital death rate, all other rows", "Value": s["death_rate_nonzero"]},
        {"Quantity": "zero-vital rows: died at slos = 3 (earliest)",
         "Value": s["zero_rows_died_slos_eq_3"]},
        {"Quantity": f"zero-vital rows: died within slos $\\leq$ {EARLY}",
         "Value": s["zero_rows_died_slos_le_5"]},
        {"Quantity": "all training deaths", "Value": s["n_deaths"]},
        {"Quantity": "all training deaths at slos = 3", "Value": s["deaths_slos_eq_3"]},
    ], dtype=object)
    return table, s


def missingness_by_source(raw: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    dead = y.to_numpy() == 1
    early = raw["slos"].to_numpy() <= EARLY
    rows = []
    for source, cols in (("interview", INTERVIEW), ("laboratory", LABS_SHOWN)):
        for c in cols:
            m = raw[c].isna().to_numpy()
            rows.append({
                "source": source, "variable": c, "n_missing": int(m.sum()),
                "missing_rate_survivors": m[~dead].mean(), "missing_rate_deaths": m[dead].mean(),
                # among deaths: share dying within slos <= 5, variable missing vs observed
                "early_death_share_missing": early[m & dead].mean() if (m & dead).any() else np.nan,
                "early_death_share_observed": early[~m & dead].mean() if (~m & dead).any() else np.nan,
            })
    return pd.DataFrame(rows)


def outcome_groups(raw: pd.DataFrame, y: pd.Series) -> np.ndarray:
    slos = raw["slos"].to_numpy()
    return np.where(y.to_numpy() == 0, GROUPS[0],
                    np.where(slos <= EARLY, GROUPS[3], np.where(slos <= 10, GROUPS[2], GROUPS[1])))


def severity_matrix(ruled: pd.DataFrame) -> tuple[pd.DataFrame, list[bool]]:
    # categorical: integer codes of the sorted categories, NaN kept (label-free; same as Q1c screen)
    X = encode_categories(ruled[SEVERITY_NUM + SEVERITY_CAT], SEVERITY_CAT).astype(float)
    return X, [c in SEVERITY_CAT for c in X.columns]


def excess_missingness(ruled: pd.DataFrame, raw: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    X, cat_mask = severity_matrix(ruled)
    grp = outcome_groups(raw, y)
    folds = cv_splits()
    rows = []
    for target in INTERVIEW:
        miss = raw[target].isna().astype(int).to_numpy()
        p = np.empty(len(miss))
        for fit_idx, held_idx in folds:
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                               categorical_features=cat_mask,
                                               random_state=config.SEED)
            m.fit(X.iloc[fit_idx], miss[fit_idx])
            p[held_idx] = m.predict_proba(X.iloc[held_idx])[:, 1]
        for g in GROUPS:
            sel = grp == g
            rows.append({"variable": target, "group": g, "n": int(sel.sum()),
                         "observed_missing": miss[sel].mean(), "predicted_missing": p[sel].mean(),
                         "excess_pp": 100 * (miss[sel].mean() - p[sel].mean())})
    return pd.DataFrame(rows)


def main() -> None:
    ruled, raw, y = train_rows()
    zv_table, zv = zero_vitals(raw, y)
    miss = missingness_by_source(raw, y)
    exc = excess_missingness(ruled, raw, y)

    save_table(zv_table, "q1_timing_zero_vitals",
               "Zero vital signs on the training partition, values as recorded (before the value "
               "rules, which set these zeros to missing). slos: length of stay in days from study "
               "entry (post-day-3 outcome; used here only to describe the rows, never as a feature).",
               digits=3, col_format="lr", raw_cols=["Quantity"])
    save_table(miss, "q1_timing_missingness",
               "Missingness by data source on the training partition (values as recorded). Missing "
               f"rate among survivors and among in-hospital deaths; early-death share: among deaths, "
               f"the share dying within slos $\\leq$ {EARLY} days when the variable is missing vs "
               "observed. slos is used only to describe the rows.",
               digits=3, size=r"\scriptsize", col_format="llrrrrr")
    exc.to_csv(config.TABLES / "q1_timing_excess_full.csv", index=False)
    shown = exc.assign(group=exc.group.map(GROUP_TEX),
                       excess_pp=exc.excess_pp.map(lambda v: f"{v:+.1f}"))
    save_table(shown, "q1_timing_excess",
               "Observed vs predicted missingness of the interview variables (training "
               "partition, out-of-fold over the stored 5 folds). A gradient-boosting model predicts "
               "whether the variable is missing from 23 baseline and day-3 physiological covariates "
               "(no outcome, no "
               "interview variable). Excess = observed $-$ predicted missing rate, in percentage "
               "points; groups by outcome and length of stay (slos, days), used only to describe "
               "the rows. A positive excess concentrated in early deaths points to timing "
               "(the interview was not done because the patient died), not to severity.",
               digits=3, size=r"\scriptsize", raw_cols=["group", "excess_pp"],
               col_format="llrrrr",
               midrule_after=[len(GROUPS) * k - 1 for k in range(1, len(INTERVIEW))])

    summary = {
        "partition": "train",
        "folds": "stored cv_splits() (data/splits/support2_splits.json)",
        "seed": config.SEED,
        "early_death_slos_max": EARLY,
        "severity_covariates": SEVERITY_NUM + SEVERITY_CAT,
        "hgb_params": {"max_iter": 200, "learning_rate": 0.05, "random_state": config.SEED},
        "f09_zero_vitals": zv,
        "f10_missingness": miss.to_dict("records"),
        "f12_excess": exc.to_dict("records"),
    }
    save_json(summary, "q1_timing_audit")

    pd.set_option("display.width", 200)
    print(zv_table.to_string(index=False))
    print("\n", miss.round(3).to_string(index=False))
    print("\n", exc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
