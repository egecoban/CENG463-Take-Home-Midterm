"""Q2d -- class imbalance: controlled interventions at a fixed 0.5 threshold (D-38, D-11).

For each tuned configuration (results/q2_selected.json), only the imbalance handling changes:
  logistic regression: class_weight None -> "balanced";
  categorical / Gaussian NB: empirical class priors -> uniform priors (0.5 / 0.5);
  k-NN: no resampling -> random oversampling of the minority class inside the fitting rows only.
Each condition is evaluated on the stored training folds (OOF) and once on validation, at 0.5.
For comparison, the unchanged model at its frozen tuned threshold ("threshold moving") is shown, and
the dummy shows how accuracy can hide a complete failure on the minority class.

Outputs: results/tables/q2d_imbalance.{csv,tex}, q2d_imbalance_full.csv;
         results/figures/q2d_classwise_recall.{pdf,png}
Run:  python -m scripts.q2d_imbalance
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config, plotting
from src.classifiers import FAMILY_LABEL, make_model
from src.support2 import cv_splits, load_partition
from src.tables import save_table
from scripts.q2b_tune import oof
from scripts.q2c_evaluate import metrics_at

INTERVENTION = {"lr": ({"class_weight": "balanced"}, "balanced weights"),
                "catnb": ({"fit_prior": False}, "uniform class priors"),
                "gnb": ({"uniform_prior": True}, "uniform class priors"),
                "knn": ({"oversample": True}, "oversampling (train only)")}
FAMS = ["lr", "knn", "catnb", "gnb"]


def main() -> None:
    selected = json.loads((config.RESULTS / "q2_selected.json").read_text())
    X, y = load_partition("train")
    V, yv = load_partition("val")
    ytr, yv = y.to_numpy(), yv.to_numpy()
    folds = cv_splits()

    rows = []

    def add(fam, cond, params, t):
        p_oof, _ = oof(fam, params, X, y, folds)
        p_val = make_model(fam, params).fit(X, y).predict_proba(V)[:, 1]
        for part, yy, p in [("OOF (train)", ytr, p_oof), ("validation", yv, p_val)]:
            rows.append({"family": fam, "condition": cond, "threshold": t, "data": part,
                         **metrics_at(yy, p, t), "roc_auc": roc_auc_score(yy, p),
                         "pr_auc": average_precision_score(yy, p), "pred_positive_rate": float((p >= t).mean())})

    add("dummy", "majority class", {}, 0.5)
    for fam in FAMS:
        base = selected[fam]["params"]
        # the "none" rows must really have no imbalance handling
        assert base.get("class_weight") is None and not base.get("oversample") \
            and base.get("fit_prior", True) and not base.get("uniform_prior"), (fam, base)
        change, name = INTERVENTION[fam]
        add(fam, "none, t = 0.5", base, 0.5)
        add(fam, f"{name}, t = 0.5", {**base, **change}, 0.5)
        add(fam, f"none, tuned t = {selected[fam]['threshold']:.2f}", base, selected[fam]["threshold"])
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q2d_imbalance_full.csv", index=False)

    v = res[res.data == "validation"]
    o = res[res.data == "OOF (train)"].set_index(["family", "condition"])
    tab = pd.DataFrame({
        "Model": [FAMILY_LABEL[f] for f in v.family], "Imbalance handling": v.condition.values,
        "Accuracy": v.accuracy.values, "Macro-F1": v.macro_f1.values,
        "Recall_survived": v.recall_0.values, "Recall_died": v.recall_1.values,
        "Precision_died": v.precision_1.values, "Predicted_died (%)": [f"{100 * r:.1f}" for r in v.pred_positive_rate],
        "ROC-AUC": v.roc_auc.values,
        "OOF_Macro-F1": [o.loc[(f, c), "macro_f1"] for f, c in zip(v.family, v.condition)],
        "OOF_Recall died": [o.loc[(f, c), "recall_1"] for f, c in zip(v.family, v.condition)]})
    save_table(tab, "q2d_imbalance",
               "Class imbalance (25.9\\,\\% deaths): one controlled intervention per model at a fixed "
               "0.5 threshold, compared with no intervention at 0.5 and with threshold moving "
               "(the unchanged model at its frozen tuned threshold). Validation unless marked OOF "
               "(training folds). The intervention is applied only when fitting; oversampling "
               "duplicates minority rows of the fitting folds after preprocessing. The OOF Macro-F1 of the "
               "threshold-moving rows is slightly optimistic (threshold chosen on the same OOF "
               "predictions); the 0.5 rows are not optimised. For the NB models, uniform priors equal "
               "a constant shift of the log-odds, i.e. exactly a lower threshold on the unchanged model.",
               col_format=r"l>{\raggedright\arraybackslash}p{4.4cm}rrrrrrrrr", size=r"\scriptsize",
               midrule_after=[0, 3, 6, 9])
    figure(v)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string(index=False))


def figure(v: pd.DataFrame) -> None:
    """Class-wise validation recall per model and condition (grouped horizontal bars)."""
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.8), sharex=True, sharey=True)
    labels = ["no intervention, t = 0.5", "intervention, t = 0.5", "threshold moving (tuned t)"]
    for ax, fam in zip(axes, FAMS):
        g = v[v.family == fam].reset_index(drop=True)          # order: none@0.5, intervention@0.5, tuned
        ypos = np.arange(len(g))[::-1].astype(float)
        h = 0.32
        ax.barh(ypos + h / 2 + 0.01, g.recall_0, height=h, color=plotting.SERIES[0], label="survived")
        ax.barh(ypos - h / 2 - 0.01, g.recall_1, height=h, color=plotting.SERIES[1], label="died")
        for yy, r0, r1 in zip(ypos, g.recall_0, g.recall_1):
            ax.text(r0 + 0.015, yy + h / 2, f"{r0:.2f}", va="center", fontsize=7, color=plotting.TEXT)
            ax.text(r1 + 0.015, yy - h / 2, f"{r1:.2f}", va="center", fontsize=7, color=plotting.TEXT)
        ax.set_yticks(ypos, labels, fontsize=8)
        t = g.threshold.iloc[2]
        short = {"lr": "balanced weights", "knn": "oversampling", "catnb": "uniform priors",
                 "gnb": "uniform priors"}[fam]
        ax.set_title(f"{FAMILY_LABEL[fam]}\nintervention: {short}\ntuned t = {t:.2f}",
                     fontsize=8.5)
        ax.set_xlim(0, 1.15); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("validation recall"); ax.set_axisbelow(True)
        ax.grid(axis="y", visible=False)
    handles, labs = axes[0].get_legend_handles_labels()
    fig.tight_layout(w_pad=1.2)
    fig.legend(handles, labs, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.01), fontsize=8,
               title="recall of class", title_fontsize=8)
    plotting.save(fig, "q2d_classwise_recall")


if __name__ == "__main__":
    main()
