"""Q4c -- random forest: number of trees, depth and max_features; train-fold vs held-out behaviour;
how bagging and feature randomisation change tree correlation and ensemble variance.

Curves come from the Q4a grid (no new tuning). The tree-correlation analysis refits the forest at the
selected depth, leaf size and number of trees for every max_features value on the stored folds and
uses every member tree's held-out probabilities (per fold, then averaged over the 5 folds):
  rho_pred  mean pairwise Pearson correlation of two trees' probabilities over the held-out patients
  rho_err   the same for the errors p_b - y
  single-tree vs ensemble ROC-AUC (fold mean), and the exact Brier decomposition
     mean_b mean_i (p_bi - y_i)^2 = mean_i (pbar_i - y_i)^2 + mean_i var_b(p_bi)
     (average single-tree Brier = ensemble Brier + diversity), the diversity being what averaging removes.

Outputs: results/tables/q4c_max_features.{csv,tex}, q4c_rf_complexity.{csv,tex}
         results/figures/q4c_rf_curves.{pdf,png}; results/q4c_summary.json
Run:  python -m scripts.q4c_forest
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from src import config, plotting
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table
from src.trees import BASE_GRIDS, RF_CURVE_N, RF_DEPTHS, RF_MAX_FEATURES, make_classifier, \
    per_tree_positive_proba, preprocessor

MF_LABEL = lambda mf: "1.0 (bagging)" if mf == 1.0 else (f"{mf:g}" if isinstance(mf, float) else mf)


def load_rf_grid() -> pd.DataFrame:
    g = pd.read_csv(config.TABLES / "q4a_grid_results.csv")
    g = g[g.family == "rf"].copy()
    bases = BASE_GRIDS["rf"]
    for k in ("max_depth", "max_features", "min_samples_leaf"):
        g[k] = [bases[int(b)][k] for b in g.base_id]
    g["mf_key"] = g.max_features.map(MF_LABEL)
    g["depth_key"] = g.max_depth.map(lambda d: 99 if pd.isna(d) else d)
    return g


def correlation_fold(params: dict, fit_idx, held_idx, X, y) -> dict:
    pre = preprocessor().fit(X.iloc[fit_idx])
    rf = make_classifier("rf", params).fit(pre.transform(X.iloc[fit_idx]), y.iloc[fit_idx].to_numpy())
    P = per_tree_positive_proba(rf, pre.transform(X.iloc[held_idx]))
    yh = y.iloc[held_idx].to_numpy().astype(float)
    iu = np.triu_indices(P.shape[0], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r_pred = np.corrcoef(P)[iu]
        r_err = np.corrcoef(P - yh)[iu]
    pbar = P.mean(axis=0)
    E = P - yh
    G = E @ E.T / E.shape[1]                     # mean_i e_a,i e_b,i for every pair of trees
    pair_err = float(G[iu].mean())
    B = P.shape[0]
    # exact identity: ensemble Brier = single-tree Brier / B + (1 - 1/B) * mean pairwise error product
    assert abs(((pbar - yh) ** 2).mean() - (np.diag(G).mean() / B + (1 - 1 / B) * pair_err)) < 1e-12
    single_auc = [roc_auc_score(yh, p) for p in P]
    return {"rho_pred": float(np.nanmean(r_pred)), "rho_err": float(np.nanmean(r_err)),
            "n_pairs_undefined": int(np.isnan(r_pred).sum()), "pair_error_product": pair_err,
            "single_auc": float(np.mean(single_auc)), "ensemble_auc": roc_auc_score(yh, pbar),
            "single_brier": float(((P - yh) ** 2).mean()), "ensemble_brier": float(((pbar - yh) ** 2).mean()),
            "diversity": float(P.var(axis=0).mean())}


def main() -> None:
    X, y = load_partition("train")
    folds = cv_splits()
    sel = json.loads((config.RESULTS / "q4_selected.json").read_text())["rf"]
    sp = sel["params"]
    g = load_rf_grid()
    sel_mf = MF_LABEL(sp["max_features"])
    lines = list(dict.fromkeys(["1.0 (bagging)", "sqrt", sel_mf]))      # entities, fixed colour order
    at = lambda h, **kw: h[np.logical_and.reduce([(h[k].isna() if v is None else h[k] == v)
                                                  for k, v in kw.items()])]

    # ---- correlation analysis across max_features ------------------------------------------------
    jobs = [(mf, k) for mf in RF_MAX_FEATURES for k in range(len(folds))]
    out = Parallel(n_jobs=-1)(delayed(correlation_fold)({**sp, "max_features": mf}, folds[k][0], folds[k][1], X, y)
                              for mf, k in jobs)
    corr = {}
    for mf in RF_MAX_FEATURES:
        fo = [o for (m, _), o in zip(jobs, out) if m == mf]
        corr[MF_LABEL(mf)] = {k: float(np.mean([f[k] for f in fo])) for k in fo[0]}
    rows = []
    n_sel = sp["n_estimators"]
    for mf in RF_MAX_FEATURES:
        lab = MF_LABEL(mf)
        r = at(g, max_depth=sp["max_depth"], min_samples_leaf=sp["min_samples_leaf"], n_estimators=n_sel)
        r = r[r.mf_key == lab].iloc[0]
        c = corr[lab]
        n_cols = {"sqrt": 7, "log2": 5}.get(mf) if isinstance(mf, str) else max(1, int(mf * 49))
        rows.append({"Max features": lab + (" (selected)" if lab == sel_mf else ""), "Columns_per split": n_cols,
                     "RHOPRED": c["rho_pred"], "RHOERR": c["rho_err"],
                     "Single-tree_ROC-AUC": c["single_auc"], "Ensemble_ROC-AUC": c["ensemble_auc"],
                     "Single-tree_Brier": c["single_brier"], "Diversity": c["diversity"],
                     "Pairwise_error product": f"{c['pair_error_product']:.4f}",
                     "Ensemble_Brier": c["ensemble_brier"], "Train-fold_ROC-AUC": r.train_roc_auc_mean,
                     "OOF_Macro-F1": r.oof_macro_f1_best_t})
    mft = pd.DataFrame(rows)
    save_table(mft, "q4c_max_features",
               f"Random forest, effect of max\\_features at the selected depth "
               f"({'unlimited' if sp['max_depth'] is None else sp['max_depth']}), min leaf "
               f"{sp['min_samples_leaf']} and {n_sel} trees (5 stored folds; 49 encoded columns). "
               "$\\bar\\rho_{pred}$, $\\bar\\rho_{err}$: mean pairwise correlation of two member trees' "
               "held-out probabilities and errors ($p - y$). ROC-AUC and Brier score: held-out, mean over "
               "folds (single tree: mean over the member trees). Exact decomposition: single-tree Brier = "
               "ensemble Brier + diversity (mean variance of the member predictions), so the diversity is "
               "the error that averaging removes. Pairwise error product: mean over tree pairs of "
               "mean$_i$ $(p_{a,i} - y_i)(p_{b,i} - y_i)$; exactly, ensemble Brier = single-tree Brier / $B$ + "
               "$(1 - 1/B)$ $\\times$ pairwise error product, so with many trees the ensemble error is the error the "
               "trees share. $\\bar\\rho_{err}$ is approximately this shared part divided by each tree's own error "
               "variance (the errors have mean $\\approx$ 0). "
               "Train-fold ROC-AUC: in-sample on the fitting folds; OOF "
               "Macro-F1 at the configuration's own threshold (Q4a).",
               digits=3, size=r"\scriptsize", col_format="lrrrrrrrrrrr")
    tex = config.TABLES / "q4c_max_features.tex"
    tex.write_text(tex.read_text().replace("RHOPRED", r"$\bar\rho_{pred}$").replace("RHOERR", r"$\bar\rho_{err}$"))

    # ---- complexity table (depth) ---------------------------------------------------------------------
    crow = []
    for lab in lines:
        h = at(g, min_samples_leaf=sp["min_samples_leaf"], n_estimators=n_sel)
        h = h[h.mf_key == lab].sort_values("depth_key")
        for _, r in h.iterrows():
            crow.append({"Max features": lab, "Max depth": "unlimited" if pd.isna(r.max_depth) else str(int(r.max_depth)),
                         "Train-fold_ROC-AUC": r.train_roc_auc_mean, "Held-out_ROC-AUC": r.oof_roc_auc,
                         "Gap": r.train_roc_auc_mean - r.oof_roc_auc,
                         "Train-fold_Macro-F1": r.train_macro_f1_at_t_mean, "OOF_Macro-F1": r.oof_macro_f1_best_t})
    ct = pd.DataFrame(crow)
    save_table(ct, "q4c_rf_complexity",
               f"Random forest, depth curve ({n_sel} trees, min leaf {sp['min_samples_leaf']}): training-fold "
               "(in-sample, fitting folds) vs held-out (pooled OOF) ROC-AUC and Macro-F1 (both at the "
               "configuration's own OOF threshold).", digits=3, size=r"\scriptsize",
               midrule_after=[len(RF_DEPTHS) * i - 1 for i in range(1, len(lines))])

    # ---- figure ---------------------------------------------------------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.2), sharey="row")
    depth_ticks = ["unl." if d is None else str(d) for d in RF_DEPTHS]
    for i, lab in enumerate(lines):
        col = plotting.SERIES[i]
        h = at(g, min_samples_leaf=sp["min_samples_leaf"], n_estimators=n_sel)
        h = h[h.mf_key == lab].sort_values("depth_key")
        x = np.arange(len(h))
        axes[0, 0].plot(x, h.oof_roc_auc, color=col, marker="o", ms=3.5, label=f"{lab}{' (selected)' if lab == sel_mf else ''}: held-out")
        axes[0, 0].plot(x, h.train_roc_auc_mean, color=col, ls="--", lw=1.4, label=f"{lab}: training folds")
        axes[1, 0].plot(x, h.oof_macro_f1_best_t, color=col, marker="o", ms=3.5)
        axes[1, 0].plot(x, h.train_macro_f1_at_t_mean, color=col, ls="--", lw=1.4)
        h = at(g, max_depth=sp["max_depth"], min_samples_leaf=sp["min_samples_leaf"])
        h = h[h.mf_key == lab].sort_values("n_estimators")
        axes[0, 1].plot(h.n_estimators, h.oof_roc_auc, color=col, marker="o", ms=3)
        axes[0, 1].plot(h.n_estimators, h.train_roc_auc_mean, color=col, ls="--", lw=1.4)
        axes[1, 1].plot(h.n_estimators, h.oof_macro_f1_best_t, color=col, marker="o", ms=3)
        axes[1, 1].plot(h.n_estimators, h.train_macro_f1_at_t_mean, color=col, ls="--", lw=1.4)
    for ax in axes[:, 0]:
        ax.set_xticks(np.arange(len(RF_DEPTHS)), depth_ticks)
        ax.axvline(RF_DEPTHS.index(sp["max_depth"]), color=plotting.TEXT_2, lw=0.8, ls=":")
    for ax in axes[:, 1]:
        ax.set_xscale("log")
        ax.set_xticks([1, 10, 100, 500], ["1", "10", "100", "500"])
        ax.axvline(n_sel, color=plotting.TEXT_2, lw=0.8, ls=":")
    axes[1, 0].set_xlabel(f"max_depth ({n_sel} trees)")
    axes[1, 1].set_xlabel("number of trees (log scale)")
    axes[0, 0].set_ylabel("ROC-AUC")
    axes[1, 0].set_ylabel("Macro-F1 (own OOF threshold)")
    axes[0, 0].set_title("(a) depth")
    axes[0, 1].set_title(f"(b) number of trees (depth {'unl.' if sp['max_depth'] is None else sp['max_depth']})")
    axes[0, 0].legend(loc="lower right", fontsize=7, title="max_features", title_fontsize=7)
    axes[0, 0].set_ylim(top=1.005)
    fig.text(0.5, -0.01, f"min_samples_leaf = {sp['min_samples_leaf']}; dotted line = selected value; "
             "dashed = training folds (in-sample), solid = held-out (pooled OOF)",
             ha="center", fontsize=8, color=plotting.TEXT_2)
    fig.tight_layout()
    plotting.save(fig, "q4c_rf_curves")

    summary = {"selected": sel, "correlation_by_max_features": corr, "curve_n": RF_CURVE_N,
               "lines": lines}
    save_json(summary, "q4c_summary")
    pd.set_option("display.width", 250)
    print(mft.round(4).to_string(index=False))
    print(ct.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
