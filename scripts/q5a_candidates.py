"""Q5a -- the six frozen candidates: cross-validation (mean and SD over the 5 stored folds) and the
validation comparison; single-core cost of the categorical NB (the other five come from Q4e).

Candidates (D-64): logistic regression and categorical NB (Q2), decision tree, random forest,
AdaBoost, gradient boosting (Q4). Configurations and thresholds are frozen; nothing is tuned.
CV scores are recomputed per fold from the stored OOF probabilities (fold model k predicts fold k)
at the frozen threshold and must equal the Q2b / Q4a grid values. The models are refitted on the
training partition and must reproduce the saved Q2c / Q4e validation probabilities.

Outputs: results/tables/q5a_candidates.{csv,tex}, q5a_candidates_full.csv, q5a_fold_scores.csv, q5a_cost.csv
         results/figures/q5a_fold_scores.{pdf,png}
         results/predictions/q5_oof.csv, q5_val.csv; results/q5a_summary.json
Run:  python -m scripts.q5a_candidates
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.q2c_evaluate import metrics_at
from scripts.q4e_evaluate import FIT_REPEATS, PREDICT_REPEATS
from src import config, plotting
from src.candidates import CANDIDATES, LABEL, SHORT, frozen, make_candidate
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table

PRED_DIR = config.RESULTS / "predictions"


def fold_scores(y, p, folds, t) -> pd.DataFrame:
    rows = []
    for k, (_, h) in enumerate(folds):
        m = metrics_at(y[h], p[h], t)
        rows.append({"fold": k + 1, "macro_f1": m["macro_f1"], "roc_auc": roc_auc_score(y[h], p[h]),
                     "pr_auc": average_precision_score(y[h], p[h])})
    return pd.DataFrame(rows)


def grid_row(fam: str, fr: dict) -> pd.Series:
    if fr[fam]["source"] == "q2":
        g = pd.read_csv(config.TABLES / "q2b_grid_results.csv")
        cid = json.loads((config.RESULTS / "q2_selected.json").read_text())[fam]["config_id"]
        return g[(g.family == fam) & (g.config_id == cid)].iloc[0]
    g = pd.read_csv(config.TABLES / "q4a_grid_results.csv")
    return g[(g.family == fam) & g.selected].iloc[0]


def main() -> None:
    fr = frozen()
    X, y = load_partition("train")
    V, yv_s = load_partition("val")
    yt, yv = y.to_numpy(), yv_s.to_numpy()
    folds = cv_splits()

    # ---- OOF probabilities of the frozen candidates (stored in Q2b / Q4a) -------------------------------
    q2o, q4o = pd.read_csv(PRED_DIR / "q2_oof.csv"), pd.read_csv(PRED_DIR / "q4_oof.csv")
    assert (q2o.y.to_numpy() == yt).all() and (q4o.y.to_numpy() == yt).all()
    oof = {f: (q2o if fr[f]["source"] == "q2" else q4o)[f].to_numpy() for f in CANDIDATES}
    pd.DataFrame({"row": np.arange(len(yt)), "y": yt, **oof}).to_csv(PRED_DIR / "q5_oof.csv", index=False)

    # ---- validation: refit on train, must reproduce Q2c / Q4e ------------------------------------------
    q2v, q4v = pd.read_csv(PRED_DIR / "q2_val.csv"), pd.read_csv(PRED_DIR / "q4_val.csv")
    val, max_diff = {}, {}
    for f in CANDIDATES:
        p = make_candidate(f, fr[f]["params"]).fit(X, y).predict_proba(V)[:, 1]
        saved = (q2v if fr[f]["source"] == "q2" else q4v)[f].to_numpy()
        max_diff[f] = float(np.max(np.abs(p - saved)))
        assert max_diff[f] < 1e-12, (f, max_diff[f])
        val[f] = p
    pd.DataFrame({"row": np.arange(len(yv)), "y": yv, **val}).to_csv(PRED_DIR / "q5_val.csv", index=False)

    # ---- CV per fold + validation table ---------------------------------------------------------------
    rows, fold_rows = [], []
    for f in CANDIDATES:
        t = fr[f]["threshold"]
        fs = fold_scores(yt, oof[f], folds, t)
        g = grid_row(f, fr)
        for k in ("macro_f1", "roc_auc", "pr_auc"):           # equal to the tuning grid's fold values
            assert abs(fs[k].mean() - g[f"fold_{k}_mean"]) < 1e-12 and abs(fs[k].std(ddof=1) - g[f"fold_{k}_sd"]) < 1e-12
        fold_rows += [{"family": f, **r} for r in fs.to_dict(orient="records")]
        mv = metrics_at(yv, val[f], t)
        rows.append({"family": f, "source": fr[f]["source"].upper(), "threshold": t,
                     **{f"cv_{k}_{s}": getattr(fs[k], s)() if s == "mean" else fs[k].std(ddof=1)
                        for k in ("macro_f1", "roc_auc", "pr_auc") for s in ("mean", "sd")},
                     "cv_macro_f1_min": fs.macro_f1.min(), "cv_macro_f1_max": fs.macro_f1.max(),
                     "val_macro_f1": mv["macro_f1"], "val_macro_f1_at_0.5": metrics_at(yv, val[f], 0.5)["macro_f1"],
                     "val_accuracy": mv["accuracy"], "val_roc_auc": roc_auc_score(yv, val[f]),
                     "val_pr_auc": average_precision_score(yv, val[f]), "val_recall_1": mv["recall_1"]})
    res = pd.DataFrame(rows)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(config.TABLES / "q5a_fold_scores.csv", index=False)
    res.to_csv(config.TABLES / "q5a_candidates_full.csv", index=False)

    # Pearson correlation of per-fold Macro-F1 between models: is the fold-to-fold variation shared?
    wide = folds_df.pivot(index="fold", columns="family", values="macro_f1")[CANDIDATES]
    fold_corr = wide.corr().where(np.triu(np.ones((6, 6), bool), 1)).stack().mean()

    pm = lambda m, s: f"{m:.3f} $\\pm$ {s:.3f}"
    tab = pd.DataFrame({
        "Model": [LABEL[f] for f in res.family], "Source": res.source,
        "Threshold": [f"{t:.2f}" for t in res.threshold],
        "CV_Macro-F1": [pm(a, b) for a, b in zip(res.cv_macro_f1_mean, res.cv_macro_f1_sd)],
        "CV_ROC-AUC": [pm(a, b) for a, b in zip(res.cv_roc_auc_mean, res.cv_roc_auc_sd)],
        "CV_PR-AUC": [pm(a, b) for a, b in zip(res.cv_pr_auc_mean, res.cv_pr_auc_sd)],
        "Val_Macro-F1": res.val_macro_f1, "Val_ROC-AUC": res.val_roc_auc, "Val_PR-AUC": res.val_pr_auc})
    save_table(tab, "q5a_candidates",
               "The six frozen Q5 candidates (configurations and thresholds from Q2 / Q4, not re-tuned). CV: "
               "mean $\\pm$ SD over the 5 stored training folds, each fold scored by the model that did not "
               "see it (Macro-F1 at the frozen threshold). Validation: refitted on the whole training "
               f"partition, {len(yv):,} patients, the Q2c / Q4e predictions reproduced exactly.",
               raw_cols=["CV_Macro-F1", "CV_ROC-AUC", "CV_PR-AUC"], size=r"\scriptsize", col_format="llrrrrrrr")

    # ---- cost of the categorical NB (same method as Q4e) -----------------------------------------------
    fit_s, pred_s = [], []
    m = None
    for _ in range(FIT_REPEATS):
        m = make_candidate("catnb", fr["catnb"]["params"])
        t0 = time.perf_counter(); m.fit(X, y); fit_s.append(time.perf_counter() - t0)
    for _ in range(PREDICT_REPEATS):
        t0 = time.perf_counter(); m.predict_proba(V); pred_s.append(time.perf_counter() - t0)
    q4c = pd.read_csv(config.TABLES / "q4e_validation_full.csv").set_index("family")
    cost = [{"family": f, "fit_s": float(q4c.loc[f, "fit_s"]), "predict_s": float(q4c.loc[f, "predict_s"]),
             "measured_in": "Q4e"} for f in ["lr", "tree", "rf", "ada", "gb"]]
    cost.append({"family": "catnb", "fit_s": float(np.median(fit_s)), "predict_s": float(np.median(pred_s)),
                 "fit_s_min": float(np.min(fit_s)), "fit_s_max": float(np.max(fit_s)), "measured_in": "Q5a"})
    cost = pd.DataFrame(cost).set_index("family").loc[CANDIDATES].reset_index()
    cost.to_csv(config.TABLES / "q5a_cost.csv", index=False)

    # ---- figure: per-fold Macro-F1, folds connected across models ---------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(CANDIDATES))
    for k in wide.index:
        ax.plot(x, wide.loc[k].to_numpy(), color=plotting.GRID, lw=1.2, marker="o", ms=3.5, mfc=plotting.TEXT_2,
                mec="none", zorder=1)
        ax.annotate(f"fold {k}", (x[-1], wide.loc[k].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=7, color=plotting.TEXT_2, va="center")
    ax.errorbar(x, res.cv_macro_f1_mean, yerr=res.cv_macro_f1_sd, fmt="o", color=plotting.SERIES[0], ms=7,
                capsize=4, lw=1.6, zorder=3, label="mean $\\pm$ SD over folds")
    ax.plot(x, res.val_macro_f1, "D", color=plotting.SERIES[1], ms=6, zorder=4, label="validation")
    ax.set_xticks(x, [SHORT[f] for f in CANDIDATES])
    ax.set_ylabel("Macro-F1 (frozen threshold)")
    ax.set_xlim(-0.4, len(x) - 0.2)
    ax.legend(loc="lower left", fontsize=7.5)
    ax.set_title("grey lines: the same CV fold scored by each candidate", fontsize=8, color=plotting.TEXT_2)
    fig.tight_layout()
    plotting.save(fig, "q5a_fold_scores")

    save_json({"frozen": fr, "validation_max_abs_diff_vs_saved": max_diff,
               "mean_pairwise_fold_correlation_macro_f1": float(fold_corr),
               "candidates": res.set_index("family").to_dict(orient="index"),
               "cost": cost.set_index("family").to_dict(orient="index")}, "q5a_summary")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    print(wide.round(4).to_string())
    print("mean pairwise fold correlation:", round(fold_corr, 3))
    print(cost.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
