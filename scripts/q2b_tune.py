"""Q2b -- hyper-parameter tuning of the Q2 classifiers on the stored 5 training folds (D-36).

Every configuration of every family is evaluated with the same protocol: the whole pipeline is
refitted on the 4 fitting folds and predicts the 5th; the pooled out-of-fold (OOF) probabilities
give the configuration's best Macro-F1 threshold (grid 0.01 ... 0.99, ties -> closest to 0.5).
Selection per family: OOF Macro-F1 at that threshold, tie-break OOF PR-AUC. Dummy: threshold 0.5.
Only the training partition is read.

Edge check: if a selected numeric hyper-parameter lies on the border of its grid, values beyond
the border are evaluated as a diagnostic only (never selectable); reported in q2b_edge_check.

Outputs: results/tables/q2b_grid_results.csv (every configuration),
         q2b_tuning_summary.{csv,tex}, q2b_preprocessing.{csv,tex}, q2b_edge_check.{csv,tex}
         results/figures/q2b_tuning_curves.{pdf,png}
         results/predictions/q2_oof.csv (OOF probabilities of the selected configurations)
         results/q2_selected.json (frozen configurations + thresholds, used by Q2c-e, Q4, Q5)
Run:  python -m scripts.q2b_tune
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config
from src import plotting
from src.classifiers import (FAMILY_LABEL, GRIDS, THRESHOLDS, best_threshold, describe, macro_f1_curve,
                             make_model)
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table

PRED_DIR = config.RESULTS / "predictions"
PRED_DIR.mkdir(exist_ok=True)


def oof(family: str, params: dict, X: pd.DataFrame, y: pd.Series, folds) -> tuple[np.ndarray, int]:
    """OOF probability of the positive class; also counts convergence warnings."""
    p = np.empty(len(y))
    n_warn = 0
    for fit_idx, held_idx in folds:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            m = make_model(family, params).fit(X.iloc[fit_idx], y.iloc[fit_idx])
        n_warn += sum(issubclass(x.category, ConvergenceWarning) for x in w)
        p[held_idx] = m.predict_proba(X.iloc[held_idx])[:, 1]
    return p, n_warn


def fold_metrics(y: np.ndarray, p: np.ndarray, folds, t: float) -> dict:
    """Per-fold Macro-F1 at threshold t, ROC-AUC and PR-AUC -> mean and SD (ddof=1)."""
    i = int(np.argmin(np.abs(THRESHOLDS - t)))
    f1, auc, ap = [], [], []
    for _, h in folds:
        f1.append(macro_f1_curve(y[h], p[h])[i])
        auc.append(roc_auc_score(y[h], p[h]))
        ap.append(average_precision_score(y[h], p[h]))
    out = {}
    for k, v in {"macro_f1": f1, "roc_auc": auc, "pr_auc": ap}.items():
        out[f"fold_{k}_mean"], out[f"fold_{k}_sd"] = float(np.mean(v)), float(np.std(v, ddof=1))
    return out


def evaluate(family: str, cfg_id: int, params: dict, X, y, folds) -> dict:
    t0 = time.perf_counter()
    p, n_warn = oof(family, params, X, y, folds)
    yv = y.to_numpy()
    if family == "dummy":
        t = 0.5
        f1_t = float(macro_f1_curve(yv, p)[np.argmin(np.abs(THRESHOLDS - 0.5))])
    else:
        t, f1_t = best_threshold(yv, p)
    row = {"family": family, "config_id": cfg_id, **{f"param_{k}": v for k, v in params.items()},
           "oof_macro_f1_best_t": f1_t, "threshold": t,
           "oof_macro_f1_at_0.5": float(macro_f1_curve(yv, p)[np.argmin(np.abs(THRESHOLDS - 0.5))]),
           "oof_roc_auc": roc_auc_score(yv, p), "oof_pr_auc": average_precision_score(yv, p),
           **fold_metrics(yv, p, folds, t), "convergence_warnings": n_warn,
           "seconds": time.perf_counter() - t0}
    return row, p


# numeric hyper-parameters (grid order = increasing) and the values tried beyond each border
EDGE_VALUES = {("lr", "C"): ([1e-4], [316.2, 1000.0]), ("knn", "k"): ([3], [201, 301]),
               ("catnb", "alpha"): ([0.001], [10.0, 20.0]), ("catnb", "bins"): ([3], [20, 30]),
               ("gnb", "var_smoothing"): ([1e-11], [0.2, 0.3, 0.5, 1.0, 2.0, 5.0])}


def edge_check(grid, selected, X, y, folds) -> pd.DataFrame:
    rows = []
    for (fam, name), (below, above) in EDGE_VALUES.items():
        values = sorted({prm[name] for prm in GRIDS[fam]})
        v = selected[fam]["params"][name]
        if v not in (values[0], values[-1]):
            continue
        for new in (below if v == values[0] else above):
            prm = {**selected[fam]["params"], name: new}
            p, _ = oof(fam, prm, X, y, folds)
            t, f1 = best_threshold(y.to_numpy(), p)
            rows.append({"Model": FAMILY_LABEL[fam], "Parameter": name, "Selected value": v,
                         "Value beyond grid": new, "OOF_Macro-F1": f1, "Threshold": t,
                         "OOF_PR-AUC": average_precision_score(y, p),
                         "Selected_OOF Macro-F1": selected[fam]["oof_macro_f1"]})
    return pd.DataFrame(rows)


def tables(grid: pd.DataFrame, selected: dict, edge: pd.DataFrame) -> None:
    rows = []
    for fam, s in selected.items():
        r = grid[(grid.family == fam) & (grid.config_id == s["config_id"])].iloc[0]
        rows.append({"Model": FAMILY_LABEL[fam], "Configs": s["n_configs"],
                     "Selected configuration": describe(fam, s["params"]),
                     "Threshold": f"{s['threshold']:.2f}",
                     "OOF_Macro-F1": r.oof_macro_f1_best_t,
                     "Fold_Macro-F1": f"{r.fold_macro_f1_mean:.3f} $\\pm$ {r.fold_macro_f1_sd:.3f}",
                     "OOF_Macro-F1_at 0.5": r["oof_macro_f1_at_0.5"],
                     "OOF_ROC-AUC": r.oof_roc_auc, "OOF_PR-AUC": r.oof_pr_auc})
    save_table(pd.DataFrame(rows), "q2b_tuning_summary",
               "Tuning on the training partition (stored 5 folds, pipeline refitted in every fold). "
               "Selected configuration per model: highest out-of-fold (OOF) Macro-F1 at the "
               "configuration's own threshold (chosen on the same OOF predictions, so slightly "
               "optimistic; equal for all models). Fold Macro-F1: mean $\\pm$ SD over the 5 folds at "
               "that threshold. The dummy uses 0.5.",
               col_format=r"lr>{\raggedright\arraybackslash}p{4.6cm}rrrrrr", size=r"\scriptsize",
               raw_cols=["Fold_Macro-F1"])

    # controlled preprocessing / representation comparison: best OOF Macro-F1 per combination
    prep = []
    for fam in ["lr", "knn", "gnb"]:
        g = grid[grid.family == fam].copy()
        if "param_imputation" not in g or g.param_imputation.isna().all():
            g["param_imputation"] = "median"
        for (imp, log), h in g.groupby(["param_imputation", "param_log"]):
            b = h.loc[h.oof_macro_f1_best_t.idxmax()]
            prep.append({"Model": FAMILY_LABEL[fam], "Imputation": imp, "Log of skewed": bool(log),
                         "Configs": len(h), "Best OOF_Macro-F1": b.oof_macro_f1_best_t,
                         "OOF_ROC-AUC": b.oof_roc_auc, "OOF_PR-AUC": b.oof_pr_auc})
    g = grid[grid.family == "catnb"]
    b = g.loc[g.oof_macro_f1_best_t.idxmax()]
    prep.append({"Model": FAMILY_LABEL["catnb"], "Imputation": "none (missing = own bin)",
                 "Log of skewed": False, "Configs": len(g), "Best OOF_Macro-F1": b.oof_macro_f1_best_t,
                 "OOF_ROC-AUC": b.oof_roc_auc, "OOF_PR-AUC": b.oof_pr_auc})
    prep = pd.DataFrame(prep)
    save_table(prep, "q2b_preprocessing",
               "Controlled preprocessing and representation choices (training partition, OOF): best "
               "configuration within each combination. Log: log(1 + x) of the six columns with "
               "$|$skewness$|$ $>$ 2 (bili, crea, wblc, glucose, hday, scoma). Gaussian NB always "
               "uses median imputation; categorical NB bins the raw values (log is irrelevant for "
               "quantile bins).", size=r"\small", midrule_after=[3, 7, 9])
    if len(edge):
        save_table(edge, "q2b_edge_check",
                   "Edge check (diagnostic, not selectable): values beyond the grid border for a "
                   "selected hyper-parameter that lies on that border; other settings as selected.",
                   size=r"\small", digits=3, col_format="llrrrrrr")
    print(prep.round(4).to_string(index=False)); print(edge.round(4).to_string(index=False))


def figure(grid: pd.DataFrame, edge: pd.DataFrame) -> None:
    """One panel per family: OOF Macro-F1 (own threshold) against the main hyper-parameter, one line
    per value of the second hyper-parameter (best over the remaining settings); for categorical NB
    only the two ends of the alpha grid and the selected alpha are drawn."""
    plotting.setup()
    import matplotlib.pyplot as plt
    spec = [("lr", "param_C", "C (inverse regularisation)", True, "param_class_weight",
             {"none": "no class weights", "balanced": "balanced class weights"}),
            ("knn", "param_k", "k (neighbours)", True, "param_weights",
             {"uniform": "uniform", "distance": "distance-weighted"}),
            ("catnb", "param_bins", "quantile bins per continuous column", False, "param_alpha",
             None),
            ("gnb", "param_var_smoothing", "var_smoothing", True, "param_log",
             {False: "no log", True: "log of skewed columns"})]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), sharey=True)
    for ax, (fam, x, xlabel, logx, line, labels) in zip(axes, spec):
        g = grid[grid.family == fam].copy()
        if line == "param_class_weight":
            g[line] = g[line].fillna("none")
        if labels is None:                      # catnb: grid ends + selected alpha
            a_sel = g[g.selected].iloc[0][line]
            labels = {a: f"alpha = {a:g}" + (" (selected)" if a == a_sel else "")
                      for a in sorted({0.01, 5.0, a_sel})}
        for i, (val, lab) in enumerate(labels.items()):
            h = g[g[line] == val].groupby(x).oof_macro_f1_best_t.max()
            ax.plot(h.index, h.values, color=plotting.SERIES[i], marker="o", ms=4, label=lab)
        if fam == "gnb" and len(edge):
            e = edge[edge.Model == FAMILY_LABEL["gnb"]]
            sel0 = g[g.selected].iloc[0]
            ax.plot([sel0[x], *e["Value beyond grid"]], [sel0.oof_macro_f1_best_t, *e["OOF_Macro-F1"]],
                    color=plotting.SERIES[0], marker="o", ms=4, markevery=list(range(1, len(e) + 1)),
                    ls=":", mfc="white", label="beyond grid (diagnostic)")
        sel = g[g.selected].iloc[0]
        ax.plot(sel[x], sel.oof_macro_f1_best_t, marker="o", ms=11, mfc="none", mec=plotting.TEXT,
                mew=1.2, ls="none", label="selected")
        if logx:
            ax.set_xscale("log")
        if fam == "knn":
            ks = sorted(g[x].unique())
            ax.set_xticks(ks, [f"{k:g}" for k in ks]); ax.minorticks_off()
        ax.set_title(FAMILY_LABEL[fam]); ax.set_xlabel(xlabel)
        ax.legend(loc="lower right", fontsize=7)
    axes[0].set_ylabel("OOF Macro-F1 (own threshold)")
    axes[0].set_ylim(0.66, 0.74)
    fig.tight_layout()
    plotting.save(fig, "q2b_tuning_curves")


def main() -> None:
    X, y = load_partition("train")
    folds = cv_splits()
    jobs = [(fam, i, prm) for fam, grid in GRIDS.items() for i, prm in enumerate(grid)]
    out = Parallel(n_jobs=-1)(delayed(evaluate)(f, i, prm, X, y, folds) for f, i, prm in jobs)
    grid = pd.DataFrame([r for r, _ in out])
    probs = {(r["family"], r["config_id"]): p for r, p in out}

    selected, oof_cols = {}, {"row": np.arange(len(y)), "y": y.to_numpy()}
    for fam, g in grid.groupby("family", sort=False):
        best = g.sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0]
        cid = int(best.config_id)
        selected[fam] = {"config_id": cid, "params": GRIDS[fam][cid], "threshold": float(best.threshold),
                         "oof_macro_f1": float(best.oof_macro_f1_best_t),
                         "oof_pr_auc": float(best.oof_pr_auc), "oof_roc_auc": float(best.oof_roc_auc),
                         "n_configs": len(g)}
        oof_cols[fam] = probs[(fam, cid)]
    grid["selected"] = [selected[f]["config_id"] == c for f, c in zip(grid.family, grid.config_id)]
    grid.to_csv(config.TABLES / "q2b_grid_results.csv", index=False)
    pd.DataFrame(oof_cols).to_csv(PRED_DIR / "q2_oof.csv", index=False)
    save_json(selected, "q2_selected")

    edge = edge_check(grid, selected, X, y, folds)
    tables(grid, selected, edge)
    figure(grid, edge)

    pd.set_option("display.width", 250)
    cols = ["family", "config_id", "oof_macro_f1_best_t", "threshold", "oof_macro_f1_at_0.5", "oof_roc_auc",
            "oof_pr_auc", "fold_macro_f1_mean", "fold_macro_f1_sd", "convergence_warnings"]
    print(grid[grid.selected][cols].round(4).to_string(index=False))
    print(json.dumps({k: v["params"] for k, v in selected.items()}, indent=1))
    print("total convergence warnings:", int(grid.convergence_warnings.sum()),
          "| total fit seconds:", round(grid.seconds.sum(), 1))


if __name__ == "__main__":
    main()
