"""Q1a -- dataset audit of SUPPORT2 (label-free except the overall class distribution, D-13).

Outputs
  results/tables/q1a_audit_columns.{csv,tex}   one row per raw column, with decision + reason
  results/tables/q1a_class_distribution.{csv,tex}
  results/tables/q1a_high_correlations.{csv,tex}   |Spearman r| >= 0.6 among numeric columns
  results/q1a_summary.json                      shape, duplicates, value-rule counts, ...
Run:  python -m scripts.q1a_audit
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.support2 import (COLUMN_DECISIONS, FEATURE_SETS, TARGET, apply_value_rules, load_raw)
from src.tables import save_json, save_table


def main() -> None:
    df = load_raw()
    missing_decisions = set(df.columns) ^ set(COLUMN_DECISIONS)
    assert not missing_decisions, f"columns without a documented decision: {missing_decisions}"

    # ---- per-column audit ------------------------------------------------------------------
    rows = []
    for c in df.columns:
        s = df[c]
        numeric = pd.api.types.is_numeric_dtype(s)
        decision, reason = COLUMN_DECISIONS[c]
        row = {
            "column": c,
            "type": "numeric" if numeric else "categorical",
            "missing_n": int(s.isna().sum()),
            "missing_pct": 100 * s.isna().mean(),
            "n_unique": int(s.nunique()),
            "min": s.min() if numeric else np.nan,
            "median": s.median() if numeric else np.nan,
            "max": s.max() if numeric else np.nan,
            "zeros_n": int((s == 0).sum()) if numeric else np.nan,
            "skew": s.skew() if numeric else np.nan,
            "decision": decision,
            "reason": reason,
        }
        rows.append(row)
    audit = pd.DataFrame(rows)
    audit["zeros_n"] = audit["zeros_n"].astype("Int64")  # counts stay integers; NA for categorical
    order = {"target": 0, "keep (main)": 1, "drop": 2}
    audit = audit.sort_values(["decision", "column"], key=lambda k: k.map(order) if k.name == "decision" else k)
    save_table(audit, "q1a_audit_columns",
               "SUPPORT2 column audit (all 9,105 rows, label-free). Decision column refers to the "
               "main feature set; see FINDINGS D-06/D-06c.", digits=2,
               col_format="llrrrrrrrrll")

    # ---- class distribution (overall; allowed by D-13) ------------------------------------
    vc = df[TARGET].value_counts().sort_index()
    cls = pd.DataFrame({"class": ["survived (0)", "died in hospital (1)"],
                        "n": vc.values, "pct": 100 * vc.values / vc.sum()})
    save_table(cls, "q1a_class_distribution", "Class distribution of hospdead (all rows).", digits=2)

    # ---- duplicates -------------------------------------------------------------------------
    dup = {
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "duplicates_ignoring_id": int(df.drop(columns="id").duplicated().sum()),
        "id_unique": bool(df["id"].is_unique),
        "duplicates_on_main_features": int(df[FEATURE_SETS["main"].columns].duplicated().sum()),
    }

    # ---- anomalous values (label-free) ----------------------------------------------------
    _, rule_counts = apply_value_rules(df)
    vit = df[["meanbp", "hrt", "resp"]].eq(0)
    anomalies = {
        "value_rules_D15": rule_counts,
        "rows_with_any_zero_vital": int(vit.any(axis=1).sum()),
        "rows_with_two_or_more_zero_vitals": int((vit.sum(axis=1) >= 2).sum()),
        "rows_meanbp0_and_hrt0": int((vit["meanbp"] & vit["hrt"]).sum()),
        "alb_values_above_6": sorted(df.loc[df.alb > 6, "alb"].round(2).tolist()),
        "glucose_values_below_20": sorted(df.loc[df.glucose < 20, "glucose"].round(2).tolist()),
        "edu_above_25_n": int((df.edu > 25).sum()),
        "wblc_below_0.5_n": int((df.wblc < 0.5).sum()),
        "dzclass_is_function_of_dzgroup": bool((df.groupby("dzgroup")["dzclass"].nunique() == 1).all()),
    }

    # ---- redundancy among numeric columns (label-free) ------------------------------------
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and c not in ("id", TARGET)]
    corr = df[num_cols].corr(method="spearman")
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(num_cols) for b in num_cols[i + 1:]
             if abs(corr.loc[a, b]) >= 0.6]
    hc = pd.DataFrame(pairs, columns=["col_a", "col_b", "spearman_r"])
    hc["both_in_main"] = [a in FEATURE_SETS["main"].columns and b in FEATURE_SETS["main"].columns
                          for a, b in zip(hc.col_a, hc.col_b)]
    hc = hc.reindex(hc.spearman_r.abs().sort_values(ascending=False).index)
    save_table(hc, "q1a_high_correlations",
               "Numeric column pairs with $|r_s| \\geq 0.6$ (Spearman; all rows, pairwise complete). "
               "Dropped outcome-type columns (e.g.\\ death, slos) appear only for documentation; "
               "the target hospdead is excluded.",
               digits=3)

    summary = {
        "shape": list(df.shape),
        "n_columns_by_decision": audit.decision.value_counts().to_dict(),
        "feature_set_sizes": {k: len(v.columns) for k, v in FEATURE_SETS.items()},
        "class_distribution": {"n": vc.to_dict(), "pct": (100 * vc / vc.sum()).round(3).to_dict()},
        "duplicates": dup,
        "anomalies": anomalies,
        "n_high_corr_pairs": len(hc),
    }
    save_json(summary, "q1a_summary")

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_rows", 100)
    print(audit.drop(columns=["reason"]).round(2).to_string(index=False))
    print("\n", cls.round(2).to_string(index=False))
    print("\nHigh correlations:\n", hc.round(3).to_string(index=False))
    import json
    print("\nSummary:", json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
