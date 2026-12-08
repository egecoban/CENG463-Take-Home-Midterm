"""D-14 / D-25 -- systematic leakage screen of the main feature set (training partition only).

For every main-set feature: out-of-fold ROC-AUC of a single-feature HistGradientBoosting model
(stored 5-fold assignment; HGB handles NaN natively, categoricals as native categories) and the
AUC of its missing-value indicator; for every category with n >= 30 its outcome rate; plus an
all-features OOF AUC as a plausibility reference. Flags: AUC > 0.80, or a category with 0 % / 100 %
outcome. Also reported (not a flag): the death rate among rows where a feature is missing and the
risk ratio P(death | missing) / P(death | observed), because the AUC of a rarely missing indicator
is capped near 0.5 and cannot reveal rare but outcome-related missingness (added 2026-12-03 after an
external check; the flag rule and the feature set are unchanged). Makes finding F-13 final.

Outputs: results/tables/q1c_leakage_screen.{csv,tex}, q1c_category_rates.{csv,tex},
         results/q1c_leakage_screen.json
Run:  python -m scripts.q1c_leakage_screen
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src import config
from src.support2 import CATEGORICAL, FEATURE_SETS, cv_splits, load_partition
from src.tables import save_json, save_table

AUC_FLAG = 0.80
MIN_CAT_N = 30


def encode_categories(X: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Integer codes (sorted category list, NaN kept as NaN); label-free."""
    out = X.copy()
    for c in cols:
        cats = sorted(out[c].dropna().unique())
        out[c] = out[c].map({v: i for i, v in enumerate(cats)}).astype(float)
    return out


def oof_proba(X: pd.DataFrame, y: pd.Series, folds, cat_mask) -> np.ndarray:
    p = np.empty(len(y))
    for fit_idx, held_idx in folds:
        m = HistGradientBoostingClassifier(random_state=config.SEED, categorical_features=cat_mask)
        m.fit(X.iloc[fit_idx], y.iloc[fit_idx])
        p[held_idx] = m.predict_proba(X.iloc[held_idx])[:, 1]
    return p


def main() -> None:
    fs = FEATURE_SETS["main"]
    X, y = load_partition("train")
    folds = cv_splits()
    Xe = encode_categories(X, CATEGORICAL)

    rows = []
    for c in fs.columns:
        is_cat = c in CATEGORICAL
        p = oof_proba(Xe[[c]], y, folds, [is_cat])
        miss = X[c].isna()
        if miss.any():
            a = roc_auc_score(y, miss.astype(int))
            miss_auc = max(a, 1 - a)
            # rare missingness: the indicator's AUC is capped near 0.5 (AUC = 0.5 + (TPR - FPR) / 2),
            # so the outcome rate among missing rows and the risk ratio are reported as well
            rate_miss, rate_obs = y[miss].mean(), y[~miss].mean()
            rr = rate_miss / rate_obs
        else:
            miss_auc = rate_miss = rr = np.nan
        rows.append({"feature": c, "type": "categorical" if is_cat else "numeric",
                     "missing_pct": 100 * miss.mean(), "single_feature_oof_auc": roc_auc_score(y, p),
                     "missing_indicator_auc": miss_auc, "death_rate_missing": rate_miss,
                     "risk_ratio": rr})
    screen = pd.DataFrame(rows).sort_values("single_feature_oof_auc", ascending=False)
    screen["flag"] = (screen.single_feature_oof_auc > AUC_FLAG) | (screen.missing_indicator_auc > AUC_FLAG)

    cat_rows = []
    for c in CATEGORICAL:
        g = pd.DataFrame({"v": X[c].fillna("(missing)"), "y": y}).groupby("v").y.agg(["size", "mean"])
        for v, r in g.iterrows():
            cat_rows.append({"feature": c, "category": v, "n": int(r["size"]),
                             "death_rate": r["mean"], "assessed": bool(r["size"] >= MIN_CAT_N)})
    cats = pd.DataFrame(cat_rows)
    assessed = cats[cats.assessed]
    cats["flag"] = cats.assessed & cats.death_rate.isin([0.0, 1.0])

    p_all = oof_proba(Xe[fs.columns], y, folds, [c in CATEGORICAL for c in fs.columns])
    all_auc = roc_auc_score(y, p_all)

    save_table(screen, "q1c_leakage_screen",
               "Leakage screen on the training partition (stored 5 folds): out-of-fold ROC-AUC of a "
               "single-feature gradient-boosting model, and ROC-AUC of the feature's missing-value "
               "indicator (direction-free). Flag: AUC $>$ 0.80. All 25 features together: OOF ROC-AUC "
               f"{all_auc:.3f}. Death rate missing: in-hospital death rate among rows where the "
               "feature is missing; RR = P(death $\\mid$ missing) / P(death $\\mid$ observed), i.e. "
               "relative to the rows where the feature is observed (not to the overall rate). For "
               "rare missingness the indicator's AUC is capped near 0.5 (AUC = 0.5 + (TPR $-$ FPR)/2), "
               "so the AUC rule cannot flag it; the RR can (vital-sign zeros, set to missing by the "
               "value rules: RR $\\approx$ 2.2--2.3). sod and temp have one missing row each, so "
               "their rate and RR carry no information.", digits=3, size=r"\scriptsize")
    save_table(cats, "q1c_category_rates",
               f"In-hospital death rate per category (training partition). Categories with n $<$ "
               f"{MIN_CAT_N} are listed but not assessed. Flag: 0\\,\\% or 100\\,\\% death rate.",
               digits=3, size=r"\scriptsize")
    summary = {"all_features_oof_auc": all_auc, "auc_flag": AUC_FLAG,
               "flagged_features": screen[screen.flag].feature.tolist(),
               "flagged_categories": cats[cats.flag][["feature", "category"]].to_dict("records"),
               "most_extreme_assessed_category_rates": {
                   "min": assessed.loc[assessed.death_rate.idxmin()].to_dict(),
                   "max": assessed.loc[assessed.death_rate.idxmax()].to_dict()},
               "screen": screen.to_dict("records")}
    save_json(summary, "q1c_leakage_screen")

    pd.set_option("display.width", 200)
    print(screen.round(3).to_string(index=False))
    print("\n", cats.round(3).to_string(index=False))
    print(f"\nall 25 features OOF AUC: {all_auc:.3f}")
    print("flagged features:", summary["flagged_features"], "| flagged categories:", summary["flagged_categories"])


if __name__ == "__main__":
    main()
