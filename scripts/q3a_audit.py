"""Q3a -- EPA audit and grouped split (D-48 to D-52).

Creates (or verifies) the grouped 60 / 20 / 20 split and documents the data before any model is fitted.
Label use: the target `comb08` is used only on the TRAINING partition (target distribution, leakage
evidence, noise floor, correlations), except the split check (D-52): the split-balance table reports
the target mean, SD, median and range of every partition, and the figure overlays the validation
histogram on the training one (validation labels are used for model comparison later anyway). Test
labels enter only that one-line summary; no decision depends on it. Label-free counts (missing values,
number of distinct values, unseen category levels, identical predictor rows) cover all in-scope rows.

Outputs
  data/splits/epa_splits.json                       (created once; later runs verify it)
  results/tables/q3a_audit_grouped.{csv,tex}         84 raw columns in decision groups
  results/tables/q3a_audit_columns.csv               one row per raw column (decision, reason, |r_s|)
  results/tables/q3a_leakage_evidence.{csv,tex}      why the excluded columns are leakage (train)
  results/tables/q3a_features.{csv,tex}              the 15 predictors: source, train range, missing
  results/tables/q3a_rare_levels.{csv,tex}           categorical levels with < 50 training rows
  results/tables/q3a_split_balance.{csv,tex}         partitions and training folds
  results/tables/q3a_outliers.{csv,tex}              unusual values (train) and the decision
  results/tables/q3a_noise_floor.{csv,tex}           spread of comb08 among identical predictor rows
  results/figures/q3a_split_check.{pdf,png}
  results/q3a_summary.json
Run:  python -m scripts.q3a_audit
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src import config, epa, plotting
from src.tables import save_json, save_table

MIN_FREQ = 50            # D-51 rare-level threshold for `make`
NOT_AVAILABLE = (-1, 0)  # the file's codes for "not available" in numeric columns
REAL_ZERO = {"youSaveSpend"}   # 0 = same 5-year cost as the average car (no -1 / NaN codes)

GROUPS = [  # (group, columns, decision, reason)
    ("Target", [epa.TARGET], "target",
     "Combined city/highway fuel economy (MPG), EPA label value (D-48)."),
    ("Predictor sources", list(k for k in epa.SOURCES if k != "fuelType"), "used (15 features)",
     "Vehicle design known before the fuel-economy test; engineered row-wise into the D-51 "
     "features (see the feature table). atvType also defines the scope (D-49)."),
    ("Same test", epa.SAME_TEST, "excluded (leakage)",
     "Other results of the same EPA test: comb08 is the 55/45 harmonic mean of city and highway "
     "MPG; U* are unadjusted, *U unrounded, *A08 alternative-fuel (E85) results."),
    ("Derived from MPG", epa.DERIVED_FROM_MPG, "excluded (leakage)",
     "Deterministic functions of fuel economy: CO2 = fuel carbon / MPG, barrels and fuel cost "
     "= distance / MPG, EPA scores and the gas-guzzler tax are MPG bands."),
    ("Electric / second fuel", epa.ELECTRIC, "excluded",
     "Plug-in and EV fields, empty in scope (charge240 non-zero in 4 rows). Non-empty only "
     "fuelType2 = E85 and rangeA (E85 range, MPG-derived) for FFVs (captured by is_ffv) and "
     "evMotor (hybrid battery free text; captured by is_hybrid)."),
    ("Interior volumes", epa.VOLUMES, "excluded",
     "Passenger / luggage volume; 0 = not measured for 66--89 % of in-scope rows (structural for "
     "pickups, vans and SUVs), so the value mostly encodes the vehicle type."),
    ("Free text / group key", epa.TEXT, "excluded",
     "eng_dscr and trans_dscr: free-text codes (many levels, partly redundant with the features); "
     "model / baseModel: group key of the split only (D-52)."),
    ("Metadata", epa.META, "excluded", "Record identifiers and database timestamps; no vehicle property."),
    ("Redundant", ["fuelType"], "excluded",
     "Combination of fuelType1 and fuelType2 (e.g. 'Gasoline or E85'); both are covered."),
]

# leakage evidence shown in the report (numeric columns; Spearman with comb08 on train)
EVIDENCE = [("city08", "city MPG of the same test"), ("highway08", "highway MPG of the same test"),
            ("UCity", "unadjusted city MPG"), ("comb08U", "unrounded comb08"),
            ("combA08", "combined MPG on E85 (FFVs)"),
            ("co2TailpipeGpm", "tailpipe CO2 = fuel carbon / MPG"),
            ("barrels08", "annual barrels = distance / MPG"),
            ("fuelCost08", "annual fuel cost (distance / MPG, times price)"),
            ("youSaveSpend", "5-year cost vs. an average car"),
            ("feScore", "EPA fuel-economy score (1--10 MPG bands)")]

FEATURE_NOTES = {
    "year": ("continuous", "year", "--"),
    "displ": ("continuous", "displ", "imputed in the pipeline (Q3b)"),
    "cylinders": ("continuous", "cylinders", "Mazda RX-7 (rotary) and 2 Subaru RX Turbo rows without engine data; imputed in the pipeline"),
    "gears": ("continuous", "trany (gear count)", "CVT (flag cvt) or trany missing; imputed in the pipeline. Dual-range `4-spd Doubled' = 8"),
    "turbo": ("binary", "tCharger", "empty = no turbocharger"),
    "supercharger": ("binary", "sCharger", "empty = no supercharger"),
    "cvt": ("binary", "trany", "--"),
    "is_hybrid": ("binary", "atvType", "empty = conventional"),
    "is_ffv": ("binary", "atvType", "empty = conventional"),
    "VClass": ("categorical", "VClass", "--"),
    "drive": ("categorical", "drive", "own level `not_recorded'"),
    "fuelType1": ("categorical", "fuelType1", "--"),
    "trans_type": ("categorical", "trany (first word)", "trany missing; imputed in the pipeline"),
    "startStop": ("categorical", "startStop", "own level `not_recorded' (recorded from 2000 on)"),
    "make": ("categorical", "make", f"one-hot, makes with < {MIN_FREQ} training rows merged"),
}


def _row_key(df: pd.DataFrame) -> pd.Series:
    """One 64-bit hash per row of predictor values (missing values compare as equal)."""
    return pd.util.hash_pandas_object(df, index=False)          # Series on df.index


def _valid(s: pd.Series) -> pd.Series:
    if s.name in REAL_ZERO:
        return s.notna()
    return s.notna() & ~s.isin(NOT_AVAILABLE)


def column_audit(raw: pd.DataFrame, rtr: pd.DataFrame, ytr: pd.Series) -> pd.DataFrame:
    covered = [c for _, cols, _, _ in GROUPS for c in cols]
    assert sorted(covered) == sorted(raw.columns) and len(covered) == len(set(covered)), \
        "every raw column must belong to exactly one audit group"
    rows = []
    for group, cols, decision, reason in GROUPS:
        for c in cols:
            s = raw[c]
            numeric = pd.api.types.is_numeric_dtype(s)
            m = _valid(rtr[c]) if numeric else None
            r = (rtr.loc[m, c].corr(ytr[m], method="spearman")
                 if numeric and c != epa.TARGET and m.sum() > 30 and rtr.loc[m, c].nunique() > 1 else np.nan)
            rows.append({"column": c, "group": group, "decision": decision,
                         "type": "numeric" if numeric else "text/categorical",
                         "missing_n": int(s.isna().sum()),
                         "not_available_n": int((s.notna() & ~_valid(s)).sum()) if numeric else 0,
                         "n_unique": int(s.nunique()), "train_spearman_with_comb08": r,
                         "reason": reason})
    return pd.DataFrame(rows)


def main() -> None:
    split = epa.create_or_verify_split()
    d = epa.scoped()
    raw = epa.load_raw()
    raw = raw[epa.in_scope(raw)].reset_index(drop=True)
    assert (raw["id"].to_numpy() == d["id"].to_numpy()).all()
    part = np.empty(len(d), dtype=object)
    for p in ("train", "val", "test"):
        part[split[p]] = p
    tr, rtr = d.iloc[split["train"]], raw.iloc[split["train"]]
    ytr = tr[epa.TARGET]

    # ---- 1. column audit -------------------------------------------------------------------
    audit = column_audit(raw, rtr, ytr)
    audit.to_csv(config.TABLES / "q3a_audit_columns.csv", index=False)
    grouped = []
    for group, cols, decision, reason in GROUPS:
        r = audit[audit.group == group].train_spearman_with_comb08.abs()
        grouped.append({"Group": group, "n": len(cols), "Columns": ", ".join(cols),
                        "Decision": decision,
                        "Max |Spearman r|_(train)": r.max() if r.notna().any() and group != "Predictor sources" else np.nan,
                        "Reason": reason})
    grouped = pd.DataFrame(grouped)
    save_table(grouped, "q3a_audit_grouped",
               f"EPA column audit: all {raw.shape[1]} raw columns in decision groups ({len(raw):,} in-scope "
               "vehicles, D-49). Max $|$Spearman $r|$: largest absolute Spearman correlation of a numeric column "
               "of the group with comb08 on the training partition (values $-1$ and 0, the file's "
               "codes for `not available', excluded; for youSaveSpend 0 is a real value). Per-column "
               "details: q3a\\_audit\\_columns.csv.",
               digits=3, size=r"\scriptsize",
               col_format=r">{\raggedright\arraybackslash}p{2.0cm}r>{\raggedright\arraybackslash}p{4.6cm}"
                          r">{\raggedright\arraybackslash}p{1.7cm}r>{\raggedright\arraybackslash}p{5.6cm}")

    # ---- 2. leakage evidence (train) ------------------------------------------------------
    ev = []
    for c, rel in EVIDENCE:
        m = _valid(rtr[c])
        ev.append({"Column": c, "Relation to comb08": rel, "Train_rows": int(m.sum()),
                   "Spearman_r": rtr.loc[m, c].corr(ytr[m], method="spearman")})
    ev = pd.DataFrame(ev)
    prod = rtr["co2TailpipeGpm"] * ytr
    co2_const = {f: {"median": float(prod[rtr.fuelType1 == f].median()),
                     "p05": float(prod[rtr.fuelType1 == f].quantile(0.05)),
                     "p95": float(prod[rtr.fuelType1 == f].quantile(0.95)),
                     "n": int((rtr.fuelType1 == f).sum())} for f in epa.LIQUID_FUELS}
    uc, uh = rtr["city08U"], rtr["highway08U"]
    mu = (uc > 0) & (uh > 0)
    harm_u = np.round(1 / (0.55 / uc[mu] + 0.45 / uh[mu]))
    harm_r = np.round(1 / (0.55 / rtr["city08"] + 0.45 / rtr["highway08"]))
    guz = rtr["guzzler"].notna()
    harmonic = {"rows_with_unrounded_city_hwy": int(mu.sum()),
                "exact_match_from_unrounded": float((harm_u == ytr[mu]).mean()),
                "exact_match_from_rounded": float((harm_r == ytr).mean()),
                "within_1_mpg_from_rounded": float(((harm_r - ytr).abs() <= 1).mean())}
    guzzler = {"rows": int(guz.sum()), "max_comb08": float(ytr[guz].max()),
               "max_comb08_without": float(ytr[~guz].max())}
    save_table(ev, "q3a_leakage_evidence",
               "Leakage evidence for excluded columns (training partition, "
               f"{len(tr):,} vehicles; rows with a valid value). Exact relations: "
               f"round(1 / (0.55 / city + 0.45 / highway)) reproduces comb08 for "
               f"{100 * harmonic['exact_match_from_rounded']:.1f}\\,\\% of rows from the rounded and "
               f"{100 * harmonic['exact_match_from_unrounded']:.1f}\\,\\% from the unrounded city / highway "
               f"values; co2TailpipeGpm $\\times$ comb08 $\\approx$ "
               f"{co2_const['Regular Gasoline']['median']:,.0f} for gasoline and "
               f"{co2_const['Diesel']['median']:,.0f} for diesel (grams of CO2 per gallon); all "
               f"{guzzler['rows']:,} gas-guzzler rows have comb08 $\\leq$ {guzzler['max_comb08']:.0f}.",
               digits=3, col_format=r"l>{\raggedright\arraybackslash}p{5.6cm}rr")

    # ---- 3. predictors: source, training range, missing (all in-scope rows, label-free) ----
    feats = []
    for f in epa.FEATURES:
        kind, source, handling = FEATURE_NOTES[f]
        s, st = d[f], tr[f]
        if kind == "continuous":
            summary = f"{st.min():g} to {st.max():g} (median {st.median():g})"
        elif kind == "binary":
            summary = f"{100 * st.mean():.1f} % = 1"
        else:
            summary = f"{st.nunique()} levels"
        missing = int(s.isna().sum())
        if f in ("drive", "startStop"):
            missing = int((s == "not_recorded").sum())
        feats.append({"Feature": f, "Type": kind, "Source": source, "Training values": summary,
                      "Missing_(in scope)": missing, "Handling": handling})
    feats = pd.DataFrame(feats)
    save_table(feats, "q3a_features",
               f"The {len(epa.FEATURES)} predictors (D-51), engineered row-wise from the raw columns. "
               f"Training values: training partition ({len(tr):,} rows). Missing: all {len(d):,} in-scope "
               "rows (for drive and startStop the rows recorded as `not\\_recorded'). Imputation, "
               "scaling and encoding are learned inside the model pipelines on the fitting rows only.",
               size=r"\scriptsize",
               col_format=r"lll>{\raggedright\arraybackslash}p{3.2cm}r>{\raggedright\arraybackslash}p{4.6cm}")

    # ---- 4. rare levels and unseen levels of the categorical predictors -------------------
    rare = []
    for c in epa.CATEGORICAL + [epa.MAKE]:
        counts = tr[c].value_counts()
        seen = set(counts.index)
        row = {"Feature": c, "Levels_(train)": len(counts), f"Levels_with {MIN_FREQ}+ rows": int((counts >= MIN_FREQ).sum()),
               f"Train rows_in levels < {MIN_FREQ}": int(counts[counts < MIN_FREQ].sum())}
        for p in ("val", "test"):                      # label-free: only level names are compared
            v = d.loc[part == p, c]
            row[f"{p.capitalize()} rows_unseen level"] = int((~v.isin(seen) & v.notna()).sum())
        rare.append(row)
    rare = pd.DataFrame(rare)
    enc = OneHotEncoder(min_frequency=MIN_FREQ, handle_unknown="infrequent_if_exist",
                        sparse_output=False).fit(tr[[epa.MAKE]])
    infrequent = enc.infrequent_categories_[0]
    make_check = {"makes_in_train": int(tr[epa.MAKE].nunique()),
                  "onehot_columns": int(len(enc.get_feature_names_out())),
                  "makes_merged": int(len(infrequent)),
                  "train_rows_merged": int(tr[epa.MAKE].isin(infrequent).sum()),
                  "makes_in_scope_with_50_rows_all_partitions": int((d[epa.MAKE].value_counts() >= 50).sum())}
    save_table(rare, "q3a_rare_levels",
               f"Categorical predictors: levels in the training partition, levels with at least "
               f"{MIN_FREQ} training rows, and rows in rarer levels; validation / test rows whose level "
               f"never occurs in training (label-free). For make, levels with fewer than {MIN_FREQ} "
               f"training rows are merged into one `infrequent' column, which also receives unseen makes "
               f"({make_check['makes_merged']} makes merged, {make_check['onehot_columns']} make columns). "
               "Handling of the rare levels of the other categoricals is decided with the pipelines (Q3b).",
               raw_cols=[], size=r"\small")

    # ---- 5. split balance: partitions and training folds ----------------------------------
    fold = np.asarray(split["cv_fold"])
    def describe(name, sub):
        y = sub[epa.TARGET]
        return {"Set": name, "Rows": len(sub), "Share_(%)": 100 * len(sub) / len(d),
                "Groups": sub["group"].nunique(), "Makes": sub[epa.MAKE].nunique(),
                "Years": f"{sub.year.min():.0f}--{sub.year.max():.0f}", "Median_year": sub.year.median(),
                "Hybrid_(%)": 100 * sub.is_hybrid.mean(), "Diesel_(%)": 100 * (sub.fuelType1 == "Diesel").mean(),
                "comb08_mean": y.mean(), "comb08_SD": y.std(), "comb08_median": y.median(),
                "comb08_min--max": f"{y.min():.0f}--{y.max():.0f}"}
    bal = [describe(p.capitalize() if p != "val" else "Validation", d[part == p]) for p in ("train", "val", "test")]
    bal += [describe(f"Train fold {k + 1}", tr[fold == k]) for k in range(config.N_CV_FOLDS)]
    bal = pd.DataFrame(bal)
    bal["Median_year"] = [f"{v:.0f}" for v in bal["Median_year"]]       # no thousands separator
    save_table(bal, "q3a_split_balance",
               "Grouped split (D-52): partitions and the five training folds. No make + baseModel group "
               "occurs in two partitions or two folds. Shares of fold rows refer to all in-scope rows. The "
               "comb08 summaries of validation and test are descriptive only (split check); no decision "
               "uses them.", digits=1, size=r"\scriptsize", midrule_after=[2])

    # ---- 6. target distribution and correlations (train) ----------------------------------
    q = ytr.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    target = {"n": len(ytr), "mean": ytr.mean(), "sd": ytr.std(), "skew": ytr.skew(),
              "quantiles": {str(k): v for k, v in q.items()}, "min": ytr.min(), "max": ytr.max(),
              "log_skew": np.log(ytr).skew()}
    corr = tr[epa.CONTINUOUS].corr(method="spearman")
    pairs = [{"a": a, "b": b, "spearman_r": corr.loc[a, b]} for i, a in enumerate(epa.CONTINUOUS)
             for b in epa.CONTINUOUS[i + 1:]]
    corr_with_y = {c: tr[c].corr(ytr, method="spearman") for c in epa.CONTINUOUS}

    # ---- 7. unusual values (train) --------------------------------------------------------
    q1_, q3_ = ytr.quantile([0.25, 0.75])
    upper = q3_ + 1.5 * (q3_ - q1_)
    hi = tr[ytr > upper]
    out = pd.DataFrame([
        {"Variable": "comb08", "Rule": f"$>$ Q3 + 1.5 IQR = {upper:.1f} MPG", "Train_rows": len(hi),
         "What they are": f"{100 * hi.is_hybrid.mean():.0f} % hybrids; other: small diesel / "
                          "gasoline cars", "Decision": "keep (real vehicles)"},
        {"Variable": "comb08", "Rule": f"$<$ Q1 $-$ 1.5 IQR = {q1_ - 1.5 * (q3_ - q1_):.1f} MPG",
         "Train_rows": int((ytr < q1_ - 1.5 * (q3_ - q1_)).sum()), "What they are": "--", "Decision": "--"},
        {"Variable": "cylinders", "Rule": "$\\geq$ 12", "Train_rows": int((tr.cylinders >= 12).sum()),
         "What they are": "exotic / luxury engines", "Decision": "keep"},
        {"Variable": "displ", "Rule": "$\\geq$ 7 L", "Train_rows": int((tr.displ >= 7).sum()),
         "What they are": "large truck / sports-car engines", "Decision": "keep"},
        {"Variable": "gears", "Rule": "$=$ 1", "Train_rows": int((tr.gears == 1).sum()),
         "What they are": "direct-drive hybrid (Koenigsegg Regera)", "Decision": "keep (genuine design)"},
    ])
    save_table(out, "q3a_outliers",
               "Unusual values in the training partition. They are genuine vehicles, not recording "
               "errors, so none is removed; their influence is examined in the Q3e residual analysis.",
               raw_cols=["Rule"], size=r"\small",
               col_format=r"ll r>{\raggedright\arraybackslash}p{4.8cm}l")

    # ---- 8. irreducible-noise floor: identical predictor rows (train) ---------------------
    key = _row_key(tr[epa.FEATURES])
    g = ytr.groupby(key.values)
    size = g.transform("size")
    dup = size >= 2
    resid = ytr - g.transform("mean")
    n_dup, k_dup = int(dup.sum()), int(key[dup].nunique())
    within_var = float((resid[dup] ** 2).sum() / (n_dup - k_dup))
    rng_ = g.agg(lambda v: v.max() - v.min())[g.size() >= 2]
    all_key = _row_key(d[epa.FEATURES])
    train_keys = set(key)
    twins = {p: float(all_key[part == p].isin(train_keys).mean()) for p in ("val", "test")}  # label-free
    noise = pd.DataFrame([
        {"Quantity": "In-scope rows that duplicate an earlier row's predictors (all partitions)",
         "Value": f"{int(all_key.duplicated().sum()):,}"},
        {"Quantity": "Training rows in groups of $\\geq$ 2 identical predictor rows",
         "Value": f"{n_dup:,} ({100 * n_dup / len(tr):.1f} \\%) in {k_dup:,} groups"},
        {"Quantity": "Groups whose comb08 values all agree", "Value": f"{100 * (rng_ == 0).mean():.1f} \\%"},
        {"Quantity": "Groups whose comb08 range is $\\geq$ 3 MPG", "Value": f"{100 * (rng_ >= 3).mean():.1f} \\%"},
        {"Quantity": "Largest comb08 range within a group", "Value": f"{rng_.max():.0f} MPG"},
        {"Quantity": "Pooled within-group SD of comb08 (noise floor for RMSE)",
         "Value": f"{np.sqrt(within_var):.2f} MPG"},
        {"Quantity": "Training SD of comb08", "Value": f"{ytr.std():.2f} MPG"},
        {"Quantity": "Implied ceiling on $R^2$ ($1 - s^2_{within} / s^2_{total}$)",
         "Value": f"{1 - within_var / ytr.var():.3f}"},
        {"Quantity": "Validation / test rows with an identical predictor row in training",
         "Value": f"{100 * twins['val']:.1f} \\% / {100 * twins['test']:.1f} \\%"},
    ])
    save_table(noise, "q3a_noise_floor",
               "Irreducible-noise floor (training partition): vehicles with identical values on all "
               f"{len(epa.FEATURES)} predictors (e.g.\\ sister models or body styles of one make and "
               "year) still differ in comb08. No model using only these predictors can separate them, so "
               "the pooled within-group SD is a rough lower bound for the RMSE (estimated on the "
               "duplicated configurations only) and $1 - s^2_{within} / s^2_{total}$ a rough ceiling "
               "for $R^2$. The last row is label-free.",
               raw_cols=["Quantity", "Value"], col_format=r">{\raggedright\arraybackslash}p{9.5cm}l")

    figure(d, part)
    summary = {"rows_in_scope": len(d), "partition_rows": {p: len(split[p]) for p in ("train", "val", "test")},
               "fold_rows": np.bincount(fold).tolist(), "harmonic_mean_check": harmonic,
               "co2_times_mpg_by_fuel": co2_const, "guzzler": guzzler, "make_encoding": make_check,
               "target_train": target, "continuous_spearman_pairs": pairs,
               "continuous_spearman_with_comb08_train": corr_with_y,
               "noise_floor": {"train_rows_duplicated": n_dup, "groups": k_dup,
                               "within_sd": np.sqrt(within_var), "train_sd": ytr.std(),
                               "r2_ceiling": 1 - within_var / ytr.var(),
                               "share_groups_range0": float((rng_ == 0).mean()),
                               "max_range": float(rng_.max()), "twins_in_train": twins,
                               "all_rows_duplicated": int(all_key.duplicated().sum())},
               "outlier_upper_fence": upper, "high_target_rows": len(hi),
               "high_target_hybrid_share": float(hi.is_hybrid.mean())}
    save_json(summary, "q3a_summary")

    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    for t in (grouped.drop(columns=["Columns", "Reason"]), ev, feats, rare, bal, out, noise):
        print(t.round(3).to_string(index=False), "\n")
    print(json.dumps({k: summary[k] for k in ("harmonic_mean_check", "guzzler", "make_encoding",
                                                "continuous_spearman_pairs", "target_train")},
                     indent=1, default=float))


def figure(d: pd.DataFrame, part: np.ndarray) -> None:
    """Split check: comb08 distribution (train and validation only; test labels are not plotted)
    and model-year mix of all three partitions (label-free)."""
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    names = {"train": "train", "val": "validation", "test": "test"}
    bins = np.arange(6.5, 61.5, 1.0)
    years = np.arange(d.year.min(), d.year.max() + 1)
    for i, p in enumerate(("train", "val", "test")):
        sub = d[part == p]
        n = len(sub)
        if p != "test":
            a1.hist(sub[epa.TARGET], bins=bins, density=True, histtype="step", lw=1.6,
                    color=plotting.SERIES[i], label=f"{names[p]} (n = {n:,})")
        share = sub.year.value_counts().reindex(years, fill_value=0) / n * 100
        a2.plot(years, share, color=plotting.SERIES[i], lw=1.6, label=names[p])
    a1.set(xlabel="comb08 (combined MPG)", ylabel="share of vehicles per 1-MPG bin",
           title="Target distribution (train, validation)", xlim=(6, 61))
    a2.set(xlabel="model year", ylabel="% of the partition's vehicles", title="Model-year mix per partition")
    a1.legend(loc="upper right"); a2.legend(loc="upper center")
    fig.tight_layout()
    plotting.save(fig, "q3a_split_check")


if __name__ == "__main__":
    main()
