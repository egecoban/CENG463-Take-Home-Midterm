"""Q1e -- dataset audit tables for the report (D-32).

Main text: grouped audit (12 groups covering all 48 columns). Appendix: per-column audit sized
for A4 portrait. Label-free statistics use all rows. Label-based statistics: the overall class
proportion (all rows, allowed by D-13) and the death rate with adlp missing vs observed (training
partition only, D-13).

Outputs: results/tables/q1e_audit_grouped.{csv,tex}, q1e_audit_columns.{csv,tex}
Run:  python -m scripts.q1e_audit_tables
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.support2 import (COLUMN_DECISIONS, FEATURE_SETS, TARGET, apply_value_rules, load_partition,
                          load_raw)
from src.tables import latex_escape, save_table


L = r">{\raggedright\arraybackslash}p"   # ragged-right paragraph column (needs the array package)


def pct(x: float) -> str:
    return f"{x:.1f}" if x >= 0.1 or x == 0 else "$<$0.1"


def num(v: float) -> str:
    """Compact number for a range cell: integers plain, |v| >= 1,000 with separators, else 2 dp."""
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.2f}"


def tex_num(v: float) -> str:
    """`num` with a typographic minus sign for negative values (LaTeX)."""
    return f"$-${num(-v)}" if v < 0 else num(v)


def missing_range(df: pd.DataFrame, cols: list[str]) -> str:
    m = 100 * df[cols].isna().mean()
    lo, hi = m.min(), m.max()
    return pct(lo) if np.isclose(lo, hi) else f"{pct(lo)}--{pct(hi)}"


def main() -> None:
    df = load_raw()
    _, counts = apply_value_rules(df)
    n = len(df)
    Xtr, ytr = load_partition("train", columns=["adlp"])
    adlp_miss = Xtr["adlp"].isna()
    d_miss, d_obs = ytr[adlp_miss].mean(), ytr[~adlp_miss].mean()
    dup_rows = int(df.duplicated().sum())
    dup_noid = int(df.drop(columns="id").duplicated().sum())

    labs = ["pafi", "alb", "bili", "crea", "bun", "wblc", "urine", "glucose", "ph"]
    groups = [
        ("Day-3 labs", labs,
         f"alb $>$ 7 ({counts['alb>7 -> NaN']} rows) and glucose $<$ 10 ({counts['glucose<10 -> NaN']}) "
         "physically impossible",
         "impossible values $\\rightarrow$ missing; impute + missing indicator"),
        ("Patient ADL (day 3)", ["adlp"],
         f"missingness informative (train: death rate {100 * d_miss:.0f}\\,\\% if missing vs "
         f"{100 * d_obs:.0f}\\,\\% if observed)",
         "keep; impute + missing indicator"),
        ("Vital signs", ["meanbp", "hrt", "resp"],
         f"zeros (meanbp {counts['meanbp==0 -> NaN']}, hrt {counts['hrt==0 -> NaN']}, "
         f"resp {counts['resp==0 -> NaN']}), partly recorded around death",
         "zero $\\rightarrow$ missing; impute, no indicator"),
        ("Other day-3 physiology", ["temp", "sod", "scoma"], "none", "impute (median)"),
        ("Baseline and history", ["age", "num.co", "hday", "diabetes", "dementia"],
         f"hday right-skewed (skewness {df['hday'].skew():.1f})", "keep"),
        ("Categorical", ["sex", "race", "ca", "dzgroup"],
         "race and sex are sensitive attributes", "one-hot; race missing $\\rightarrow$ most frequent"),
        ("Post-T0 stay data", ["slos", "charges", "totcst", "totmcst", "avtisst", "dnr", "dnrday"],
         f"not known at day 3; negative cost (totmcst min {tex_num(df['totmcst'].min())})", "drop"),
        ("Model / physician scores", ["aps", "sps", "surv2m", "surv6m", "prg2m", "prg6m"],
         "derived from earlier prognostic models or estimates", "drop"),
        ("Other outcomes", ["death", "d.time", "sfdm2"], "outcome information", "drop"),
        ("Interview variables", ["adls", "edu", "income"],
         "missingness tied to early death (timing evidence)", "drop"),
        ("Redundant / derived", ["adlsc", "dzclass"],
         "pre-imputed by the data providers; deterministic function of dzgroup", "drop"),
        ("Identifier and target", ["id", TARGET],
         f"{dup_rows} duplicate rows ({dup_noid} ignoring id); {100 * df[TARGET].mean():.1f}\\,\\% positive",
         "id dropped; hospdead = target"),
    ]
    covered = [c for _, cols, _, _ in groups for c in cols]
    assert sorted(covered) == sorted(df.columns) and len(covered) == len(set(covered)) == 48
    # group actions agree with the per-column decisions and with the feature-set roles
    kept = {c for _, cols, _, _ in groups[:6] for c in cols}
    main = FEATURE_SETS["main"]
    assert kept == {c for c, (d, _) in COLUMN_DECISIONS.items() if d == "keep (main)"} == set(main.columns)
    assert all(COLUMN_DECISIONS[c][0] == "drop" for _, cols, _, a in groups[6:11] for c in cols)
    assert COLUMN_DECISIONS["id"][0] == "drop" and COLUMN_DECISIONS[TARGET][0] == "target"
    for _, cols, _, action in groups[:6]:
        if "missing indicator" in action:
            assert set(cols) <= set(main.num_indicator), cols
        if "no indicator" in action or action.startswith("impute (median)"):
            assert set(cols) <= set(main.num_plain), cols
    n_kept = len(kept)

    grouped = pd.DataFrame([{"Group": g, "n": len(cols), "Columns": ", ".join(cols),
                             "Missing (%)": missing_range(df, cols), "Issues found": issues,
                             "Action": action} for g, cols, issues, action in groups])
    # cells with LaTeX markup are written raw: escape plain-text cells only
    save_table(grouped, "q1e_audit_grouped",
               f"Dataset audit of SUPPORT2 ({n:,} patients, {df.shape[1]} columns), grouped. Missing \\%: "
               "range over the columns of the group (all rows, before the value rules). The first six "
               f"groups ({n_kept} predictors) form "
               "the main feature set; the remaining groups are excluded. Per-column details in the "
               "appendix.", col_format=f"{L}{{2.0cm}}r{L}{{3.2cm}}l{L}{{3.6cm}}{L}{{2.9cm}}", size=r"\scriptsize",
               raw_cols=["Missing (%)", "Issues found", "Action"], midrule_after=[5])

    rows = []
    for c in df.columns:
        s = df[c]
        is_num = pd.api.types.is_numeric_dtype(s)
        rng = f"{tex_num(s.min())} -- {tex_num(s.max())}" if is_num else f"{s.nunique()} levels"
        dec, reason = COLUMN_DECISIONS[c]
        rows.append({"Column": c, "Type": "num." if is_num else "cat.",
                     "Missing (%)": pct(100 * s.isna().mean()), "Range or levels": rng,
                     "Decision": dec,
                     "Reason": latex_escape(reason.replace("timing pattern (F-12)",
                                                           "missingness tied to early death"))
                     .replace("-$>$", "$\\rightarrow$")})
    per_col = pd.DataFrame(rows)
    order = {"target": 0, "keep (main)": 1, "drop": 2}
    per_col = per_col.sort_values(["Decision", "Column"], key=lambda k: k.map(order) if k.name == "Decision"
                                  else k.str.lower()).reset_index(drop=True)
    save_table(per_col, "q1e_audit_columns",
               "Per-column audit of SUPPORT2 (all rows, before the value rules). Range: minimum -- "
               "maximum for numeric (num.) columns, number of levels for categorical (cat.) columns.",
               digits=1, col_format="llrlll", size=r"\scriptsize",
               raw_cols=["Missing (%)", "Range or levels", "Reason"],
               midrule_after=[0, int((per_col.Decision != "drop").sum()) - 1])

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 80)
    print(grouped.to_string(index=False))
    print(per_col.to_string(index=False))


if __name__ == "__main__":
    main()
