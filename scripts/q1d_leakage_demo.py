"""Q1d -- controlled leakage demonstrations (D-17, D-26 ... D-30) and the feature-set sensitivity
analysis (D-06c, descriptive only).

Every INVALID procedure is labelled as such and used only to demonstrate the problem.
Training partition: repeated stratified CV (5 folds x 10 repeats, seed 463), valid and INVALID on
the same 50 splits (paired). Validation partition: each procedure's final model (fitted on the whole
training partition) scored once; nothing is selected on validation. Test is not touched.

Variant 2d (noise features only) was added after the first run, because the validation check of
2c turned out to be confounded by the validation partition scoring ~0.02 AUC above CV (F-17, Q-04);
all earlier variants are kept unchanged.

Outputs (results/tables/q1d_*.{csv,tex}, results/figures/q1d_leakage.{pdf,png}, results/q1d_summary.json)
  q1d_leakage_results      CV mean/SD, paired INVALID - valid differences, validation score
  q1d_post_t0_add_one      main set + one post-T0 column at a time (which column carries the leak)
  q1d_sensitivity          main / conservative / liberal feature sets (descriptive)
  q1d_excluded_screen      D-30: single-feature screen of the excluded columns (reference)
Run:  python -m scripts.q1d_leakage_demo
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.q1c_leakage_screen import encode_categories, oof_proba
from src import config, plotting
from src.preprocess import build_preprocessor
from src.support2 import (COLUMN_DECISIONS, FEATURE_SETS, POST_T0_CATEGORICAL, POST_T0_NUMERIC,
                          FeatureSet, cv_splits, load_partition)
from src.tables import save_json, save_table

N_SPLITS, N_REPEATS = 5, 10
N_NOISE = 1000
K_REAL, K_NOISE = 10, 50
MAIN = FEATURE_SETS["main"]


def lr() -> LogisticRegression:
    return LogisticRegression(max_iter=5000)


def scores(y_true, p) -> tuple[float, float]:
    return roc_auc_score(y_true, p), f1_score(y_true, (p >= 0.5).astype(int), average="macro")


def cv_valid(make_pipe, X, y, splits) -> np.ndarray:
    """Valid protocol: the whole pipeline (preprocessing, selection, model) is refit per split."""
    out = []
    for fit_idx, held_idx in splits:
        m = make_pipe().fit(X.iloc[fit_idx], y.iloc[fit_idx])
        out.append(scores(y.iloc[held_idx], m.predict_proba(X.iloc[held_idx])[:, 1]))
    return np.array(out)


def cv_on_matrix(Z, y, splits) -> np.ndarray:
    """INVALID protocol: Z was produced by steps fitted on ALL training rows; only LR is refit."""
    out = []
    for fit_idx, held_idx in splits:
        m = lr().fit(Z[fit_idx], y.iloc[fit_idx])
        out.append(scores(y.iloc[held_idx], m.predict_proba(Z[held_idx])[:, 1]))
    return np.array(out)


def val_score(make_pipe, X, y, Xv, yv) -> tuple[float, float]:
    m = make_pipe().fit(X, y)
    return scores(yv, m.predict_proba(Xv)[:, 1])


def row(label, protocol, cv, cv_ref, val):
    d = {"demonstration": label, "procedure": protocol,
         "cv_auc_mean": cv[:, 0].mean(), "cv_auc_sd": cv[:, 0].std(ddof=1),
         "cv_f1_mean": cv[:, 1].mean(),
         "val_auc": val[0], "val_f1": val[1],
         "cv_minus_val_auc": cv[:, 0].mean() - val[0]}
    if cv_ref is not None:
        diff = cv[:, 0] - cv_ref[:, 0]
        d.update({"paired_diff_auc_mean": diff.mean(), "paired_diff_auc_sd": diff.std(ddof=1),
                  "share_splits_invalid_better": float((diff > 0).mean()),
                  "max_abs_paired_diff_auc": float(np.abs(diff).max())})
    else:
        d.update({"paired_diff_auc_mean": np.nan, "paired_diff_auc_sd": np.nan,
                  "share_splits_invalid_better": np.nan, "max_abs_paired_diff_auc": np.nan})
    return d


def main() -> None:
    X, y = load_partition("train")
    Xv, yv = load_partition("val")      # used only for the single final score of each procedure
    Xi, _ = load_partition("train", "INVALID_post_t0")
    Xiv, _ = load_partition("val", "INVALID_post_t0")
    splits = list(RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                          random_state=config.SEED).split(X, y))
    rows = []

    # ---- valid reference: main set, everything inside the CV ---------------------------------
    def valid_main():
        return Pipeline([("pre", build_preprocessor(MAIN)), ("clf", lr())])
    cv_ref = cv_valid(valid_main, X, y, splits)
    val_ref = val_score(valid_main, X, y, Xv, yv)
    rows.append(row("reference", "valid: main set, pipeline refit per fold", cv_ref, None, val_ref))

    # ---- leakage 1: post-T0 / outcome-derived columns (INVALID) -------------------------------
    def invalid_post():
        return Pipeline([("pre", build_preprocessor(FEATURE_SETS["INVALID_post_t0"])), ("clf", lr())])
    cv_post = cv_valid(invalid_post, Xi, y, splits)
    rows.append(row("1: post-T0 columns", "INVALID: main + slos, charges, totcst, avtisst, dnr, dnrday",
                    cv_post, cv_ref, val_score(invalid_post, Xi, y, Xiv, yv)))

    add_one = []
    for c in POST_T0_NUMERIC + POST_T0_CATEGORICAL:
        num = c in POST_T0_NUMERIC
        fs = FeatureSet(f"main+{c}", MAIN.num_indicator + ([c] if num else []), MAIN.num_plain,
                        MAIN.cat_mode, [] if num else [c], valid=False)
        cols = fs.columns

        def mk(fs=fs):
            return Pipeline([("pre", build_preprocessor(fs)), ("clf", lr())])
        cv_c = cv_valid(mk, Xi[cols], y, splits)
        v_c = val_score(mk, Xi[cols], y, Xiv[cols], yv)
        add_one.append({"added_column": c, "meaning": COLUMN_DECISIONS[c][1],
                        "cv_auc_mean": cv_c[:, 0].mean(),
                        "paired_diff_auc_mean": (cv_c[:, 0] - cv_ref[:, 0]).mean(),
                        "val_auc": v_c[0]})
    add_one = pd.DataFrame(add_one).sort_values("paired_diff_auc_mean", ascending=False)

    # ---- leakage 2a: imputation + scaling fitted on all training rows (INVALID) ---------------
    Z_a = build_preprocessor(MAIN).fit(X).transform(X)
    rows.append(row("2a: preprocessing on all rows", "INVALID: imputation + scaling fitted before CV",
                    cv_on_matrix(Z_a, y, splits), cv_ref, val_ref))   # final model = valid final model

    # ---- leakage 2b: + SelectKBest on the 49 real features ------------------------------------
    def valid_sel():
        return Pipeline([("pre", build_preprocessor(MAIN)),
                         ("sel", SelectKBest(f_classif, k=K_REAL)), ("clf", lr())])
    cv_b_valid = cv_valid(valid_sel, X, y, splits)
    val_b = val_score(valid_sel, X, y, Xv, yv)
    rows.append(row(f"2b: selection k={K_REAL}, real features",
                    "valid: preprocessing + selection refit per fold", cv_b_valid, None, val_b))
    pre_sel_b = Pipeline([("pre", build_preprocessor(MAIN)), ("sel", SelectKBest(f_classif, k=K_REAL))])
    Z_b = pre_sel_b.fit(X, y).transform(X)
    rows.append(row(f"2b: selection k={K_REAL}, real features",
                    "INVALID: preprocessing + selection fitted before CV",
                    cv_on_matrix(Z_b, y, splits), cv_b_valid, val_b))

    # ---- leakage 2c: + 1,000 pure-noise features, SelectKBest k = 50 --------------------------
    rng = np.random.default_rng(config.SEED)
    noise_cols = [f"noise_{i:04d}" for i in range(N_NOISE)]
    Xn = pd.concat([X, pd.DataFrame(rng.standard_normal((len(X), N_NOISE)), columns=noise_cols)], axis=1)
    Xvn = pd.concat([Xv, pd.DataFrame(rng.standard_normal((len(Xv), N_NOISE)), columns=noise_cols)], axis=1)

    def pre_noise():
        return ColumnTransformer([("main", build_preprocessor(MAIN), MAIN.columns),
                                  ("noise", StandardScaler(), noise_cols)])

    def valid_noise():
        return Pipeline([("pre", pre_noise()), ("sel", SelectKBest(f_classif, k=K_NOISE)), ("clf", lr())])
    cv_c_valid = cv_valid(valid_noise, Xn, y, splits)
    val_c = val_score(valid_noise, Xn, y, Xvn, yv)
    rows.append(row(f"2c: selection k={K_NOISE}, real + {N_NOISE:,} noise",
                    "valid: preprocessing + selection refit per fold", cv_c_valid, None, val_c))
    sel_c = Pipeline([("pre", pre_noise()), ("sel", SelectKBest(f_classif, k=K_NOISE))]).fit(Xn, y)
    Z_c = sel_c.transform(Xn)
    n_noise_selected = int(sum(n.startswith("noise__") for n in
                               sel_c.named_steps["pre"].get_feature_names_out()[sel_c.named_steps["sel"].get_support()]))
    rows.append(row(f"2c: selection k={K_NOISE}, real + {N_NOISE:,} noise",
                    "INVALID: preprocessing + selection fitted before CV",
                    cv_on_matrix(Z_c, y, splits), cv_c_valid, val_c))

    # ---- leakage 2d: noise features only (no real signal), SelectKBest k = 50 ------------------
    # Added after the first run: the validation check of 2c is confounded by the validation
    # partition being ~0.02 AUC "easier" than CV (see FINDINGS F-17, Q-04). Without any real signal
    # the honest AUC is 0.5 on every partition, so the validation check is unambiguous.
    Xno, Xvno = Xn[noise_cols], Xvn[noise_cols]

    def valid_noise_only():
        return Pipeline([("scale", StandardScaler()), ("sel", SelectKBest(f_classif, k=K_NOISE)), ("clf", lr())])
    cv_d_valid = cv_valid(valid_noise_only, Xno, y, splits)
    val_d = val_score(valid_noise_only, Xno, y, Xvno, yv)
    rows.append(row(f"2d: selection k={K_NOISE}, {N_NOISE:,} noise only",
                    "valid: scaling + selection refit per fold", cv_d_valid, None, val_d))
    Z_d = Pipeline([("scale", StandardScaler()), ("sel", SelectKBest(f_classif, k=K_NOISE))]).fit(Xno, y).transform(Xno)
    rows.append(row(f"2d: selection k={K_NOISE}, {N_NOISE:,} noise only",
                    "INVALID: scaling + selection fitted before CV",
                    cv_on_matrix(Z_d, y, splits), cv_d_valid, val_d))
    res = pd.DataFrame(rows)

    # ---- feature-set sensitivity (descriptive only, D-06c) ------------------------------------
    sens = []
    for name in ("main", "conservative", "liberal"):
        fs = FEATURE_SETS[name]
        Xs, _ = load_partition("train", name)
        Xsv, _ = load_partition("val", name)

        def mk(fs=fs):
            return Pipeline([("pre", build_preprocessor(fs)), ("clf", lr())])
        cv_s = cv_ref if name == "main" else cv_valid(mk, Xs, y, splits)
        v_s = val_score(mk, Xs, y, Xsv, yv)
        diff = cv_s[:, 0] - cv_ref[:, 0]
        sens.append({"feature_set": name, "n_columns": len(fs.columns),
                     "cv_auc_mean": cv_s[:, 0].mean(), "cv_auc_sd": cv_s[:, 0].std(ddof=1),
                     "paired_diff_vs_main_mean": diff.mean(), "paired_diff_vs_main_sd": diff.std(ddof=1),
                     "cv_f1_mean": cv_s[:, 1].mean(), "val_auc": v_s[0]})
    sens = pd.DataFrame(sens)

    # ---- D-30: screen of the excluded columns (reference) -------------------------------------
    excluded = [c for c, (d, _) in COLUMN_DECISIONS.items() if d == "drop" and c != "id"]
    Xe, _ = load_partition("train", columns=excluded)
    cat_ex = [c for c in excluded if not pd.api.types.is_numeric_dtype(Xe[c])]
    Xe_enc = encode_categories(Xe, cat_ex)
    folds = cv_splits()
    scr = []
    for c in excluded:
        p = oof_proba(Xe_enc[[c]], y, folds, [c in cat_ex])
        miss = Xe[c].isna()
        a = roc_auc_score(y, miss.astype(int)) if miss.any() else np.nan
        scr.append({"column": c, "reason_excluded": COLUMN_DECISIONS[c][1],
                    "single_feature_oof_auc": roc_auc_score(y, p),
                    "missing_indicator_auc": max(a, 1 - a) if miss.any() else np.nan})
    scr = pd.DataFrame(scr).sort_values("single_feature_oof_auc", ascending=False)
    scr["above_0.80"] = (scr.single_feature_oof_auc > 0.80) | (scr.missing_indicator_auc > 0.80)

    # ---- save -----------------------------------------------------------------------------------
    short = {"demonstration": "demonstration", "procedure": "procedure", "cv_auc_mean": "CV AUC",
             "cv_auc_sd": "SD", "cv_f1_mean": "CV F1", "val_auc": "val AUC", "val_f1": "val F1",
             "paired_diff_auc_mean": "diff", "paired_diff_auc_sd": "diff SD",
             "share_splits_invalid_better": "share>0"}
    max_2a = res.loc[res.demonstration.str.startswith("2a"), "max_abs_paired_diff_auc"].max()
    tab = res[list(short)].rename(columns=short)
    res.to_csv(config.TABLES / "q1d_leakage_results_full.csv", index=False)
    save_table(tab, "q1d_leakage_results",
               "Leakage demonstrations (logistic regression, training partition, 5-fold $\\times$ 10 "
               "repeated stratified CV; INVALID procedures are deliberately wrong and shown only to "
               "demonstrate the problem). Paired differences: INVALID minus its valid counterpart on "
               "the same 50 splits (ROC-AUC). Validation: the procedure's final model fitted on the "
               "whole training partition, scored once (for 2a--2d it is identical to the valid final "
               "model, since the leak affects only the CV estimate). F1: Macro-F1 at threshold 0.5. "
               "Variant 2d (pure noise) was added after the first run because the validation check "
               "of 2c is confounded by the validation partition scoring about 0.02 above CV. "
               "Columns: CV mean ROC-AUC and SD over 50 splits; CV Macro-F1; validation ROC-AUC and "
               "Macro-F1; mean and SD of the paired difference; share "
               f"of splits with a positive difference (any size: for 2a the largest |difference| is {max_2a:.1e}).",
               digits=3, size=r"\scriptsize", col_format="p{2.1cm}p{2.9cm}rrrrrrrr")
    save_table(add_one, "q1d_post_t0_add_one",
               "INVALID: main feature set plus one post-T0 column at a time (same 50 CV splits). "
               "Paired difference to the valid main-set model, ROC-AUC.", digits=3, size=r"\scriptsize")
    save_table(sens, "q1d_sensitivity",
               "Feature-set sensitivity analysis (descriptive only; the main set was fixed by "
               "availability reasoning before this comparison and is not chosen by score). Same 50 "
               "CV splits; paired difference to the main set, ROC-AUC.", digits=3, size=r"\scriptsize")
    save_table(scr, "q1d_excluded_screen",
               "Reference screen of the excluded columns (training partition, stored 5 folds, "
               "single-feature gradient boosting, same method as the main-set screen). Shows which "
               "excluded columns an AUC screen would flag and which it would miss.",
               digits=3, size=r"\scriptsize")
    summary = {"n_cv_splits": len(splits), "n_noise_features_selected_invalid_2c": n_noise_selected,
               "leakage_results": res.to_dict("records"), "post_t0_add_one": add_one.to_dict("records"),
               "sensitivity": sens.to_dict("records"), "excluded_screen": scr.to_dict("records")}
    save_json(summary, "q1d_summary")

    # ---- figure: CV estimates (valid vs INVALID) and validation score of each final model -------
    plotting.setup()
    import matplotlib.pyplot as plt
    panels = [
        [("1: post-T0 columns", "reference"), ("2a: preprocessing on all rows", "reference"),
         (f"2b: selection k={K_REAL}, real features", None),
         (f"2c: selection k={K_NOISE}, real + {N_NOISE:,} noise", None)],
        [(f"2d: selection k={K_NOISE}, {N_NOISE:,} noise only", None)],
    ]
    fig, axes = plt.subplots(2, 1, figsize=(6.6, 3.9), height_ratios=[4, 1.35])
    for ax, demos in zip(axes, panels):
        for i, (demo, ref_label) in enumerate(demos):
            d = res[res.demonstration == demo]
            inv = d[d.procedure.str.startswith("INVALID")].iloc[0]
            val = (res[res.demonstration == ref_label] if ref_label
                   else d[d.procedure.str.startswith("valid")]).iloc[0]
            yy = len(demos) - 1 - i
            first = demo == panels[0][0][0]
            for proc, off, marker, col, lab in ((val, 0.15, "o", plotting.SERIES[0], "valid procedure: CV estimate (mean ± SD)"),
                                            (inv, -0.15, "s", plotting.SERIES[1], "INVALID procedure: CV estimate (mean ± SD)")):
                ax.errorbar(proc.cv_auc_mean, yy + off, xerr=proc.cv_auc_sd, fmt=marker, color=col,
                            markersize=6, capsize=2, label=lab if first else None)
                ax.plot(proc.val_auc, yy + off, marker="D", markersize=5, linestyle="none",
                        markerfacecolor="white", markeredgecolor=plotting.SERIES[2], markeredgewidth=1.6,
                        label="validation score of the procedure's final model" if first and off > 0 else None)
        ax.set_yticks(range(len(demos)), [d for d, _ in reversed(demos)])
        ax.set_ylim(-0.6, len(demos) - 0.4)
    axes[1].axvline(0.5, color=plotting.TEXT_2, linewidth=0.8, linestyle="--")
    axes[1].text(0.502, 0.35, "chance", color=plotting.TEXT_2, fontsize=7.5)
    axes[1].set_xlabel("ROC-AUC")
    axes[0].set_title("Leakage demonstrations (training CV vs validation)")
    axes[0].legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    plotting.save(fig, "q1d_leakage")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.max_colwidth", 60)
    for name, t in [("leakage", res), ("post-T0 add-one", add_one), ("sensitivity", sens),
                    ("excluded screen", scr)]:
        print(f"\n== {name}\n", t.round(3).to_string(index=False))
    print("\nnoise features selected by INVALID 2c:", n_noise_selected, "of", K_NOISE)


if __name__ == "__main__":
    main()
