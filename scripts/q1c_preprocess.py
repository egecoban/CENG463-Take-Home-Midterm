"""Q1c -- leakage-safe preprocessing: structure, verification tests, unknown categories, and the
relevance of scaling per model family (D-16, D-21 ... D-24).

Training partition + the stored 5-fold assignment only; the validation partition is used only as
"new data" for transform checks (its labels are never read). Test is not touched.

Outputs (results/tables/q1c_*.{csv,tex}, results/q1c_summary.json)
  q1c_pipeline_structure   column groups -> steps -> number of output columns
  q1c_fold_refit_check     D-22 (a)/(b): what each CV fold's preprocessor was fitted on
  q1c_transform_stats      D-22 (c): transformed train vs validation
  q1c_unknown_category     D-23: injected unseen categories / unseen missingness
  q1c_scaling_by_family    D-24: scaled vs unscaled preprocessing for LR, kNN, GaussianNB, tree
  q1c_invariance_diagnostics  why tree / GaussianNB are not bit-identical across scalings
Run:  python -m scripts.q1c_preprocess
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.preprocess import build_preprocessor
from src.support2 import BINARY_NUMERIC, FEATURE_SETS, cv_splits, load_partition
from src.tables import save_json, save_table

FS = FEATURE_SETS["main"]
N_INJECT = 25


class FitRecorder(BaseEstimator, TransformerMixin):
    """Pass-through step that remembers which rows it was fitted on (test instrumentation)."""

    def fit(self, X, y=None):
        self.fit_index_ = np.asarray(X.index)
        return self

    def transform(self, X):
        return X


def numeric_blocks(ct):
    """(NumericBlock, scaler-or-None) for the fitted numeric groups of a ColumnTransformer."""
    out = {}
    for name in ("num_ind", "num"):
        if name in ct.named_transformers_:
            pipe = ct.named_transformers_[name]
            scaler = pipe.named_steps["scale"].named_transformers_["z"] if "scale" in pipe.named_steps else None
            out[name] = (pipe.named_steps["impute"], scaler)
    return out


def main() -> None:
    X, y = load_partition("train")
    V, _ = load_partition("val")          # labels deliberately discarded
    folds = cv_splits()
    num_cols = FS.num_indicator + FS.num_plain
    cont_cols = [c for c in num_cols if c not in BINARY_NUMERIC]
    summary: dict = {}

    # ---- A. structure of the fitted preprocessor --------------------------------------------
    ct = build_preprocessor(FS).fit(X)
    names = list(ct.get_feature_names_out())
    struct = []
    for name, _, cols in ct.transformers_:
        if name == "remainder":
            continue
        steps = {
            "num_ind": "impute (median) + missing indicators; standardise values, indicators stay 0/1",
            "num": "impute (median); standardise",
            "bin": "impute (median); kept 0/1",
            "cat": "impute (most frequent); one-hot, unknown -> all-zero",
        }[name]
        struct.append({"group": name, "n_inputs": len(cols), "inputs": ", ".join(cols), "steps": steps,
                       "n_outputs": sum(n.startswith(name + "__") for n in names)})
    struct = pd.DataFrame(struct)
    assert struct.n_outputs.sum() == len(names) == 49
    save_table(struct, "q1c_pipeline_structure",
               "Preprocessing of the main feature set (25 inputs, 49 outputs). Every step is fitted "
               "on the fitting rows only (whole training partition here; fitting folds inside CV).",
               col_format="lrp{5.2cm}p{4.2cm}r")

    # ---- B. D-22 (a)/(b): what did each fold's preprocessor learn from? ---------------------
    pipe = Pipeline([("rec", FitRecorder()), ("pre", build_preprocessor(FS)),
                     ("clf", LogisticRegression(max_iter=5000))])
    cvres = cross_validate(pipe, X, y, cv=folds, return_estimator=True, scoring="roc_auc")
    all_train_median = X[num_cols].median()
    rows = []
    for k, (est, (fit_idx, held_idx)) in enumerate(zip(cvres["estimator"], folds)):
        seen = est.named_steps["rec"].fit_index_
        assert np.array_equal(np.sort(seen), np.sort(X.index[fit_idx])), "preprocessor saw held-out rows"
        Xf = X.iloc[fit_idx]
        pre = est.named_steps["pre"]
        learned = {}
        max_scaler_err = 0.0
        for blk, scaler in numeric_blocks(pre).values():
            learned.update(blk.fill_values_)
            if scaler is not None:
                imputed = Xf[blk.columns_].astype(float).fillna(blk.fill_values_)
                max_scaler_err = max(max_scaler_err,
                                     np.abs(scaler.mean_ - imputed.mean().to_numpy()).max(),
                                     np.abs(scaler.scale_ - imputed.std(ddof=0).to_numpy()).max())
        bin_blk = pre.named_transformers_["bin"]
        learned.update(bin_blk.fill_values_)
        direct = Xf[num_cols].median()
        med_err = max(abs(learned[c] - direct[c]) for c in num_cols)
        race_mode = pre.named_transformers_["cat"].named_steps["impute"].statistics_[1]
        assert med_err == 0.0 and max_scaler_err < 1e-9
        assert race_mode == Xf["race"].mode().iloc[0]

        # corruption test: corrupt this fold's held-out rows in the full training frame, re-run the
        # whole cross-validation, and check that fold k's fitted preprocessor is unchanged. A CV
        # wiring that fitted preprocessing on all rows would change here.
        Xc = X.copy()
        hi = Xc.index[held_idx]
        Xc.loc[hi, cont_cols] = Xc.loc[hi, cont_cols] * 1000 + 7
        Xc.loc[hi, "dzgroup"] = "CORRUPTED"
        pre_c = cross_validate(pipe, Xc, y, cv=folds, return_estimator=True)["estimator"][k].named_steps["pre"]
        unchanged = np.array_equal(pre_c.transform(Xf), pre.transform(Xf))
        assert unchanged

        rows.append({"fold": k, "fit_rows": len(fit_idx), "rows_seen_by_preprocessor": len(seen),
                     "held_rows_seen": str(int(np.isin(seen, X.index[held_idx]).sum())),
                     "median_bun": learned["bun"], "median_urine": learned["urine"],
                     "median_pafi": learned["pafi"],
                     "cols_median_differs_from_all_train": int(sum(learned[c] != all_train_median[c]
                                                                   for c in num_cols)),
                     "max_abs_err_vs_direct_stats": max(med_err, max_scaler_err),
                     "unchanged_after_corrupting_held_rows": unchanged})
    rows.append({"fold": "all train", "fit_rows": len(X), "rows_seen_by_preprocessor": len(X),
                 "held_rows_seen": "--", "median_bun": all_train_median["bun"],
                 "median_urine": all_train_median["urine"], "median_pafi": all_train_median["pafi"],
                 "cols_median_differs_from_all_train": 0, "max_abs_err_vs_direct_stats": np.nan,
                 "unchanged_after_corrupting_held_rows": np.nan})
    refit = pd.DataFrame(rows)
    save_table(refit, "q1c_fold_refit_check",
               "Leakage-safety check inside 5-fold CV on the training partition: rows each fold's "
               "preprocessor was fitted on, examples of learned medians, number of the 21 numeric "
               "medians that differ from the all-training median, largest difference between "
               "learned parameters and statistics computed directly from the fitting rows, and "
               "whether the fold's fitted preprocessor is unchanged when its held-out rows are "
               "corrupted and the whole cross-validation is re-run.",
               digits=3, size=r"\scriptsize")
    summary["fold_refit"] = refit.to_dict("records")

    # ---- C. D-22 (c): transformed train vs validation ---------------------------------------
    Zt, Zv = ct.transform(X), ct.transform(V)
    is_scaled = np.array([n.split("__", 1)[1] in cont_cols for n in names])
    is_binary = ~is_scaled
    stats = []
    for part, Z in (("train", Zt), ("validation", Zv)):
        stats.append({"partition": part, "rows": Z.shape[0], "columns": Z.shape[1],
                      "NaN": int(np.isnan(Z).sum()),
                      "scaled_cols": int(is_scaled.sum()),
                      "mean_min": Z[:, is_scaled].mean(0).min(), "mean_max": Z[:, is_scaled].mean(0).max(),
                      "sd_min": Z[:, is_scaled].std(0).min(), "sd_max": Z[:, is_scaled].std(0).max(),
                      "binary_cols": int(is_binary.sum()),
                      "binary_values_in_01": bool(np.isin(Z[:, is_binary], [0.0, 1.0]).all())})
    stats = pd.DataFrame(stats)
    assert stats.NaN.sum() == 0 and stats.binary_values_in_01.all()
    assert np.abs(Zt[:, is_scaled].mean(0)).max() < 1e-9 and np.abs(Zt[:, is_scaled].std(0) - 1).max() < 1e-9
    save_table(stats, "q1c_transform_stats",
               "Transformed training and validation data (preprocessor fitted on the training "
               "partition). Scaled columns: range of column means and SDs. Validation statistics "
               "are close to, but not exactly, 0 and 1 -- as expected when nothing is fitted on it.",
               digits=3, size=r"\scriptsize")
    summary["transform_stats"] = stats.to_dict("records")

    # ---- D. D-23: unseen categories and unseen missingness -----------------------------------
    rng = np.random.default_rng(config.SEED)
    pick = rng.choice(len(V), size=3 * N_INJECT, replace=False)
    r_dz, r_race, r_age = pick[:N_INJECT], pick[N_INJECT:2 * N_INJECT], pick[2 * N_INJECT:]
    Vu = V.copy()
    Vu.loc[Vu.index[r_dz], "dzgroup"] = "UNSEEN_GROUP"
    Vu.loc[Vu.index[r_race], "race"] = "UNSEEN_RACE"
    assert X["age"].notna().all()
    Vu.loc[Vu.index[r_age], "age"] = np.nan

    model = Pipeline([("pre", build_preprocessor(FS)), ("clf", LogisticRegression(max_iter=5000))]).fit(X, y)
    pre = model.named_steps["pre"]
    Zu = pre.transform(Vu)
    idx_of = {n: i for i, n in enumerate(pre.get_feature_names_out())}
    dz_cols = [i for n, i in idx_of.items() if n.startswith("cat__dzgroup_")]
    race_cols = [i for n, i in idx_of.items() if n.startswith("cat__race_")]
    p_orig = model.predict_proba(V)[:, 1]
    p_inj = model.predict_proba(Vu)[:, 1]
    blk = numeric_blocks(pre)["num"]
    age_scaled_fill = (blk[0].fill_values_["age"] - blk[1].mean_[blk[0].columns_.index("age")]) \
        / blk[1].scale_[blk[0].columns_.index("age")]
    age_col = idx_of["num__age"]

    def outcome(rows_, check):
        return {"rows": len(rows_), "check_passed": bool(check),
                "output_columns": Zu.shape[1], "predictions_finite": bool(np.isfinite(p_inj[rows_]).all()),
                "mean_abs_change_in_p": float(np.abs(p_inj[rows_] - p_orig[rows_]).mean()),
                "max_abs_change_in_p": float(np.abs(p_inj[rows_] - p_orig[rows_]).max())}

    unk = [
        {"injection": "dzgroup = unseen value", "expected": "all dzgroup dummies 0",
         **outcome(r_dz, (Zu[np.ix_(r_dz, dz_cols)] == 0).all())},
        {"injection": "race = unseen value", "expected": "all race dummies 0",
         **outcome(r_race, (Zu[np.ix_(r_race, race_cols)] == 0).all())},
        {"injection": "age = NaN (never missing in train)", "expected": "training median, no indicator",
         **outcome(r_age, np.allclose(Zu[r_age, age_col], age_scaled_fill) and Zu.shape[1] == len(names))},
    ]
    try:
        build_preprocessor(FS, handle_unknown="error").fit(X).transform(Vu)
        err = "no error (unexpected)"
    except ValueError as e:
        err = f"ValueError: {str(e).splitlines()[0][:90]}"
    assert "unknown categories" in err, err
    unk.append({"injection": "dzgroup/race unseen, handle_unknown='error'", "expected": "transform fails",
                "rows": 2 * N_INJECT, "check_passed": err.startswith("ValueError"), "output_columns": np.nan,
                "predictions_finite": np.nan, "mean_abs_change_in_p": np.nan, "max_abs_change_in_p": np.nan})
    unk = pd.DataFrame(unk)
    assert unk.check_passed.all()
    save_table(unk, "q1c_unknown_category",
               f"Injection test on a copy of the validation partition ({N_INJECT} rows per case; "
               "logistic regression with default settings except max\\_iter = 5000, fitted on the "
               "training partition). "
               "Change in p: predicted death probability relative to the unmodified rows.",
               digits=3, size=r"\scriptsize", col_format="p{3.6cm}p{2.6cm}rrrrrr")
    summary["unknown_category"] = unk.to_dict("records")
    summary["unknown_category_error_message"] = err

    # ---- E. D-24: does scaling matter for this model family? --------------------------------
    models = {
        "Logistic regression (L2, C=1)": LogisticRegression(max_iter=10000),
        "kNN (k=5, Euclidean)": KNeighborsClassifier(),
        "Gaussian NB": GaussianNB(),
        "Decision tree (unpruned)": DecisionTreeClassifier(random_state=config.SEED),
    }
    fam_rows = []
    oof = {}
    for mname, clf in models.items():
        for scale in (True, False):
            p = np.empty(len(y))
            n_conv = 0
            fold_auc, fold_f1 = [], []
            for fit_idx, held_idx in folds:
                m = Pipeline([("pre", build_preprocessor(FS, scale=scale)), ("clf", clone(clf))])
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always", ConvergenceWarning)
                    m.fit(X.iloc[fit_idx], y.iloc[fit_idx])
                n_conv += sum(issubclass(x.category, ConvergenceWarning) for x in w)
                p[held_idx] = m.predict_proba(X.iloc[held_idx])[:, 1]
                yh = y.iloc[held_idx]
                fold_auc.append(roc_auc_score(yh, p[held_idx]))
                fold_f1.append(f1_score(yh, (p[held_idx] >= 0.5).astype(int), average="macro"))
            oof[(mname, scale)] = p
            fam_rows.append({"model": mname, "preprocessing": "scaled" if scale else "unscaled",
                             "roc_auc_mean": np.mean(fold_auc), "roc_auc_sd": np.std(fold_auc, ddof=1),
                             "macro_f1_at_0.5_mean": np.mean(fold_f1),
                             "macro_f1_at_0.5_sd": np.std(fold_f1, ddof=1),
                             "convergence_warnings": n_conv})
    fam = pd.DataFrame(fam_rows)
    agree = []
    for mname in models:
        a, b = oof[(mname, True)], oof[(mname, False)]
        agree.append({"model": mname, "same_label_share": float(((a >= 0.5) == (b >= 0.5)).mean()),
                      "max_abs_diff_p": float(np.abs(a - b).max())})
    fam = fam.merge(pd.DataFrame(agree), on="model")
    fam.loc[fam.preprocessing == "unscaled", ["same_label_share", "max_abs_diff_p"]] = np.nan
    save_table(fam, "q1c_scaling_by_family",
               "Effect of standardising the continuous columns, per model family (training "
               "partition, stored 5 folds, default hyper-parameters except max\\_iter = 10000 for "
               "logistic regression; demonstration only, not model selection). Imputation, "
               "indicators and one-hot encoding are identical in both rows. Unscaled logistic "
               "regression did not converge (lbfgs) in any fold, so its row is not a converged fit. "
               "Agreement columns compare out-of-fold predictions of the scaled and unscaled variants.",
               digits=3, size=r"\scriptsize", col_format="p{3.2cm}lrrrrrrr")
    summary["scaling_by_family"] = fam.to_dict("records")

    # ---- F. why the "invariant" families are not bit-identical (diagnostics) -----------------
    # Tree: same structure; differences only where a held-out value sits exactly on a split
    # threshold (float32 rounding of raw vs standardised values decides the side).
    # GaussianNB: var_smoothing adds 1e-9 x (largest feature variance) to every variance, so the
    # added constant depends on the scale; with an equal constant the posteriors agree.
    diag = []
    for k, (fit_idx, held_idx) in enumerate(folds):
        A = build_preprocessor(FS, scale=True).fit(X.iloc[fit_idx])
        B = build_preprocessor(FS, scale=False).fit(X.iloc[fit_idx])
        Za, Zb = A.transform(X.iloc[fit_idx]), B.transform(X.iloc[fit_idx])
        Ha, Hb = A.transform(X.iloc[held_idx]), B.transform(X.iloc[held_idx])
        yf = y.iloc[fit_idx].to_numpy()
        ta = DecisionTreeClassifier(random_state=config.SEED).fit(Za, yf)
        tb = DecisionTreeClassifier(random_state=config.SEED).fit(Zb, yf)
        same_tree = (ta.tree_.node_count == tb.tree_.node_count
                     and np.array_equal(ta.tree_.feature, tb.tree_.feature)
                     and np.array_equal(ta.tree_.n_node_samples, tb.tree_.n_node_samples)
                     and np.array_equal(ta.tree_.value, tb.tree_.value))
        assert same_tree, f"fold {k}: scaled and unscaled trees differ in structure"
        on_threshold = 0
        leaf_diff = np.where(ta.apply(Ha) != tb.apply(Hb))[0]
        pa, pb = ta.decision_path(Ha), tb.decision_path(Hb)
        for r in leaf_diff:
            na, nb = pa[r].indices, pb[r].indices
            j = next(i for i in range(min(len(na), len(nb))) if na[i] != nb[i]) - 1
            node = na[j]
            # value equal to the threshold up to float32 rounding (trees work in float32)
            on_threshold += bool(np.isclose(Hb[r, tb.tree_.feature[node]], tb.tree_.threshold[node],
                                            rtol=1e-6, atol=0))
        nb_a = GaussianNB().fit(Za, yf)
        nb_b = GaussianNB().fit(Zb, yf)
        nb_b_eq = GaussianNB(var_smoothing=1e-9 * Za.var(axis=0).max() / Zb.var(axis=0).max()).fit(Zb, yf)
        diag.append({"fold": k, "tree_structure_identical": bool(same_tree),
                     "held_rows_different_leaf": len(leaf_diff),
                     "of_which_value_at_threshold": on_threshold,
                     "nb_max_abs_diff_p_default": float(np.abs(nb_a.predict_proba(Ha)[:, 1]
                                                               - nb_b.predict_proba(Hb)[:, 1]).max()),
                     "nb_max_abs_diff_p_equal_smoothing": float(np.abs(nb_a.predict_proba(Ha)[:, 1]
                                                                       - nb_b_eq.predict_proba(Hb)[:, 1]).max())})
    diag = pd.DataFrame(diag)
    for c in ("nb_max_abs_diff_p_default", "nb_max_abs_diff_p_equal_smoothing"):
        diag[c] = [f"{v:.1e}" for v in diag[c]]
    save_table(diag, "q1c_invariance_diagnostics",
               "Why scale-invariant families are not bit-identical in practice. Decision tree: "
               "structure of the scaled and unscaled trees compared node by node; held-out rows that "
               "end in different leaves, and how many of them have a value equal to the split "
               "threshold up to float32 rounding. Gaussian NB: largest difference in predicted probability with default "
               r"\texttt{var\_smoothing} and with the same absolute smoothing constant in both scales "
               "(agreement up to $\\sim$1e-7; exact invariance would need a per-feature constant).",
               digits=6, size=r"\scriptsize")
    summary["invariance_diagnostics"] = diag.to_dict("records")
    save_json(summary, "q1c_summary")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    for name, t in [("structure", struct.drop(columns="inputs")), ("fold refit", refit),
                    ("transform stats", stats), ("unknown", unk), ("scaling by family", fam),
                    ("invariance diagnostics", diag)]:
        print(f"\n== {name}\n", t.round(4).to_string(index=False))
    print("\nerror message:", err)


if __name__ == "__main__":
    main()
