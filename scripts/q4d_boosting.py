"""Q4d -- boosting: number of rounds x learning rate x depth of the base trees (AdaBoost, gradient
boosting), training-fold vs held-out behaviour, and the scale of the boosted probabilities.

Curves come from the Q4a grid (each (depth, learning rate) fitted once per fold at 1000 rounds and
read off with staged_predict_proba; no new tuning). ROC-AUC is threshold-free; Macro-F1 is shown at
each configuration's own OOF threshold and, for the selected learning rate, also at 0.5, because
AdaBoost (SAMME) probabilities are squeezed into a narrow band, so a fixed 0.5 cut can predict
'survived' for everybody even when the ranking is good.
The probability-scale table refits the selected base configurations on the stored folds.

Outputs: results/tables/q4d_boosting.{csv,tex}, q4d_probability_scale.{csv,tex}
         results/figures/q4d_boosting_curves.{pdf,png}; results/q4d_summary.json
Run:  python -m scripts.q4d_boosting
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import config, plotting
from src.classifiers import THRESHOLDS, best_threshold, macro_f1_curve
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table
from src.trees import (ADA_RATES, BASE_GRIDS, BOOST_N_MAX, FAMILY_LABEL, GB_RATES, make_classifier,
                       preprocessor, staged_positive_proba)

RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0e3d7e"]     # ordinal blue (steps 250 ... 700)
RATES = {"ada": ADA_RATES, "gb": GB_RATES}
I05 = int(np.argmin(np.abs(THRESHOLDS - 0.5)))
SCALE_N = [10, 50, 200, 1000]


def load_boost_grid() -> pd.DataFrame:
    g = pd.read_csv(config.TABLES / "q4a_grid_results.csv")
    g = g[g.family.isin(["ada", "gb"])].copy()
    g["max_depth"] = [BASE_GRIDS[f][int(b)]["max_depth"] for f, b in zip(g.family, g.base_id)]
    g["learning_rate"] = [BASE_GRIDS[f][int(b)]["learning_rate"] for f, b in zip(g.family, g.base_id)]
    return g


def summary_table(g: pd.DataFrame, sel: dict) -> pd.DataFrame:
    rows = []
    for fam in ["ada", "gb"]:
        for (d, lr), h in g[g.family == fam].groupby(["max_depth", "learning_rate"]):
            s = h[h.selectable].sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0]
            pk = h.loc[h.oof_roc_auc.idxmax()]
            last = h[h.n_estimators == h.n_estimators.max()].iloc[0]
            is_sel = sel[fam]["params"]["max_depth"] == d and sel[fam]["params"]["learning_rate"] == lr
            rows.append({"Model": FAMILY_LABEL[fam], "Depth": int(d), "Learning_rate": f"{lr:g}",
                         "Best_rounds": int(s.n_estimators), "OOF_Macro-F1": s.oof_macro_f1_best_t,
                         "Held-out_ROC-AUC": s.oof_roc_auc, "Train-fold_ROC-AUC": s.train_roc_auc_mean,
                         "Peak AUC_rounds": int(pk.n_estimators), "Peak_held-out AUC": pk.oof_roc_auc,
                         f"Held-out AUC_at {int(last.n_estimators)}": last.oof_roc_auc,
                         f"Train-fold AUC_at {int(last.n_estimators)}": last.train_roc_auc_mean,
                         "Selected": "yes" if is_sel else ""})
    t = pd.DataFrame(rows)
    n_ada = int((t.Model == FAMILY_LABEL["ada"]).sum())
    save_table(t, "q4d_boosting",
               "Boosting grid (5 stored folds). For each base-tree depth and learning rate: the best "
               "selectable number of rounds (OOF Macro-F1 at own threshold, tie-break PR-AUC) with its "
               "held-out (pooled OOF) and training-fold (in-sample) ROC-AUC; the number of rounds at which "
               f"the held-out ROC-AUC peaks on the curve grid; both ROC-AUCs after {BOOST_N_MAX} rounds.",
               digits=3, size=r"\scriptsize", col_format="lrrrrrrrrrrl",
               midrule_after=[n_ada - 1] + [i for i in range(len(t) - 1)
                                            if t.Depth.iloc[i] != t.Depth.iloc[i + 1] and i != n_ada - 1])
    return t


def probability_scale(sel: dict, X, y, folds) -> pd.DataFrame:
    rows = []
    yv = y.to_numpy()
    # selected base configurations + the directive's example (AdaBoost stumps, rate 0.1)
    cases = [("ada", {k: v for k, v in sel["ada"]["params"].items() if k != "n_estimators"}),
             ("ada", {"max_depth": 1, "learning_rate": 0.1}),
             ("gb", {k: v for k, v in sel["gb"]["params"].items() if k != "n_estimators"})]
    for fam, base in cases:
        p = {n: np.empty(len(y)) for n in SCALE_N}
        for f, h in folds:
            pre = preprocessor().fit(X.iloc[f])
            clf = make_classifier(fam, {**base, "n_estimators": max(SCALE_N)}).fit(pre.transform(X.iloc[f]), yv[f])
            st = staged_positive_proba(clf, pre.transform(X.iloc[h]), SCALE_N)
            for n in SCALE_N:
                p[n][h] = st[n]
        for n in SCALE_N:
            q = np.percentile(p[n], [1, 50, 99])
            t, f1 = best_threshold(yv, p[n])
            rows.append({"Model": FAMILY_LABEL[fam],
                         "Base": f"depth {base['max_depth']}, rate {base['learning_rate']:g}",
                         "Rounds": n, "P1": q[0], "Median": q[1], "P99": q[2],
                         "Share_above 0.5": float((p[n] >= 0.5).mean()),
                         "ROC-AUC": roc_auc_score(yv, p[n]), "Own_threshold": f"{t:.2f}",
                         "Macro-F1_own threshold": f1, "Macro-F1_at 0.5": float(macro_f1_curve(yv, p[n])[I05])})
    t = pd.DataFrame(rows)
    save_table(t, "q4d_probability_scale",
               "Scale of the boosted probabilities (pooled OOF; selected depth and learning rate, and "
               "AdaBoost with stumps at rate 0.1 for comparison; read off after the given number of rounds). P1 / median / P99: percentiles of the predicted "
               f"death probability (base rate {yv.mean():.1%}); ".replace("%", "\\%") +
               "share above 0.5: fraction predicted `death' by a fixed 0.5 cut. A Macro-F1 of 0.426 at "
               "0.5 is the all-survived prediction.", digits=3, size=r"\scriptsize",
               col_format="llrrrrrrrrr", midrule_after=[len(SCALE_N) - 1, 2 * len(SCALE_N) - 1])
    return t


def figure(g: pd.DataFrame, sel: dict) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plotting.setup()
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2))
    for row, fam in enumerate(["ada", "gb"]):
        sp = sel[fam]["params"]
        h0 = g[(g.family == fam) & (g.max_depth == sp["max_depth"])]
        for i, lr in enumerate(RATES[fam]):
            h = h0[h0.learning_rate == lr].sort_values("n_estimators")
            kw = dict(color=RAMP[i], lw=1.6, label=f"{lr:g}")
            axes[row, 0].plot(h.n_estimators, h.train_roc_auc_mean, **kw)
            axes[row, 1].plot(h.n_estimators, h.oof_roc_auc, **kw)
            axes[row, 2].plot(h.n_estimators, h.oof_macro_f1_best_t, **kw)
            if lr == sp["learning_rate"]:
                axes[row, 2].plot(h.n_estimators, h["oof_macro_f1_at_0.5"], color=RAMP[i], lw=1.2, ls=":")
                s = h[h.n_estimators == sp["n_estimators"]].iloc[0]
                for c, v in [(0, s.train_roc_auc_mean), (1, s.oof_roc_auc), (2, s.oof_macro_f1_best_t)]:
                    axes[row, c].plot(sp["n_estimators"], v, marker="o", ms=10, mfc="none", mec=plotting.TEXT,
                                      mew=1.2, ls="none")
        axes[row, 0].set_ylabel(f"{FAMILY_LABEL[fam]}\n(depth {sp['max_depth']} trees)")
        axes[row, 2].set_ylim(0.40, 0.75)
        handles, _ = axes[row, 0].get_legend_handles_labels()
        i_sel = RATES[fam].index(sp["learning_rate"])
        handles += [Line2D([], [], color=RAMP[i_sel], lw=1.2, ls=":", label=f"rate {sp['learning_rate']:g}, cut 0.5"),
                    Line2D([], [], marker="o", ms=8, mfc="none", mec=plotting.TEXT, ls="none", label="selected")]
        axes[row, 2].legend(handles=handles, title="learning rate", title_fontsize=7, fontsize=7,
                            loc="center left", bbox_to_anchor=(1.02, 0.5))
    titles = ["training-fold ROC-AUC (in-sample)", "held-out ROC-AUC (pooled OOF)",
              "OOF Macro-F1 (own threshold)"]
    for c in range(3):
        axes[0, c].set_title(titles[c])
        for r in range(2):
            axes[r, c].set_xscale("log")
            axes[r, c].set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
        axes[1, c].set_xlabel("boosting rounds (log scale)")
    fig.tight_layout()
    plotting.save(fig, "q4d_boosting_curves")


def main() -> None:
    X, y = load_partition("train")
    folds = cv_splits()
    sel = json.loads((config.RESULTS / "q4_selected.json").read_text())
    g = load_boost_grid()
    t = summary_table(g, sel)
    ps = probability_scale(sel, X, y, folds)
    figure(g, sel)
    depth_best = {f"{m} depth {d}": float(h["OOF_Macro-F1"].max()) for (m, d), h in t.groupby(["Model", "Depth"])}
    save_json({"selected": {f: sel[f] for f in ["ada", "gb"]}, "best_by_depth": depth_best,
               "table": t.to_dict(orient="records"), "probability_scale": ps.to_dict(orient="records")},
              "q4d_summary")
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    print(ps.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
