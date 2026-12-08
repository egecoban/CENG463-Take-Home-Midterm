"""Q2c -- validation comparison of the tuned Q2 classifiers (D-37).

Each family's selected configuration (results/q2_selected.json) is fitted once on the whole
training partition and scored once on the validation partition, at its frozen OOF threshold and at
0.5. Nothing is selected or tuned here. Positive class = in-hospital death.

Outputs: results/tables/q2c_validation_metrics.{csv,tex}, q2c_per_class.{csv,tex},
         q2c_confusion.{csv,tex}; results/figures/q2c_roc_pr.{pdf,png};
         results/predictions/q2_val.csv (validation probabilities, for Q2e and Q5)
Run:  python -m scripts.q2c_evaluate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)

from src import config, plotting
from src.classifiers import FAMILY_LABEL, make_model
from src.support2 import load_partition
from src.tables import save_table

PRED_DIR = config.RESULTS / "predictions"
ORDER = ["dummy", "lr", "knn", "catnb", "gnb"]


def metrics_at(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    pred = (p >= t).astype(int)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"accuracy": accuracy_score(y, pred), "macro_f1": f1_score(y, pred, average="macro"),
            "precision_0": pr[0], "recall_0": rc[0], "f1_0": f1[0],
            "precision_1": pr[1], "recall_1": rc[1], "f1_1": f1[1],
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def main() -> None:
    selected = json.loads((config.RESULTS / "q2_selected.json").read_text())
    grid = pd.read_csv(config.TABLES / "q2b_grid_results.csv")
    X, y = load_partition("train")
    V, yv = load_partition("val")
    yv = yv.to_numpy()

    probs, rows = {}, []
    for fam in ORDER:
        s = selected[fam]
        p = make_model(fam, s["params"]).fit(X, y).predict_proba(V)[:, 1]
        probs[fam] = p
        cv = grid[(grid.family == fam) & (grid.config_id == s["config_id"])].iloc[0]
        for kind, t in [("tuned", s["threshold"]), ("0.5", 0.5)]:
            if fam == "dummy" and kind == "tuned":
                continue
            rows.append({"family": fam, "threshold_kind": kind, "threshold": t,
                         **metrics_at(yv, p, t), "roc_auc": roc_auc_score(yv, p),
                         "pr_auc": average_precision_score(yv, p),
                         "cv_macro_f1_mean": cv.fold_macro_f1_mean if kind == "tuned" or fam == "dummy" else np.nan,
                         "cv_macro_f1_sd": cv.fold_macro_f1_sd if kind == "tuned" or fam == "dummy" else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q2c_validation_full.csv", index=False)
    pd.DataFrame({"row": np.arange(len(yv)), "y": yv, **probs}).to_csv(PRED_DIR / "q2_val.csv", index=False)

    lab = lambda r: FAMILY_LABEL[r.family]
    thr = lambda r: f"{r.threshold:.2f}" + (" (tuned)" if r.threshold_kind == "tuned" else "")
    # main table: one row per model at its frozen threshold (+ dummy at 0.5)
    main_rows = res[(res.threshold_kind == "tuned") | (res.family == "dummy")]
    tab = pd.DataFrame({
        "Model": [lab(r) for r in main_rows.itertuples()],
        "Threshold": [thr(r) for r in main_rows.itertuples()],
        "Accuracy": main_rows.accuracy.values, "Macro-F1": main_rows.macro_f1.values,
        "ROC-AUC": main_rows.roc_auc.values, "PR-AUC": main_rows.pr_auc.values,
        "CV_Macro-F1": [f"{m:.3f} $\\pm$ {s:.3f}" for m, s in zip(main_rows.cv_macro_f1_mean, main_rows.cv_macro_f1_sd)],
    })
    save_table(tab, "q2c_validation_metrics",
               "Validation results (1,821 patients, 25.9\\,\\% deaths). Each model is fitted once on "
               "the training partition with its tuned configuration and its threshold frozen from "
               "the training OOF predictions. CV Macro-F1: mean $\\pm$ SD over the 5 training folds "
               "at the same threshold (slightly optimistic: the threshold was chosen on these OOF "
               "predictions). PR-AUC of a random ranking = 0.259 (the prevalence).",
               raw_cols=["CV_Macro-F1"])

    # per-class metrics and confusion matrices: every model at its tuned threshold and at 0.5
    pc = res.assign(Model=[lab(r) for r in res.itertuples()], Threshold=[thr(r) for r in res.itertuples()])
    pc = pc.sort_values(["family", "threshold_kind"], key=lambda k: k.map({f: i for i, f in enumerate(ORDER)})
                        if k.name == "family" else k.map({"tuned": 0, "0.5": 1}))
    per_class = pc[["Model", "Threshold", "precision_0", "recall_0", "f1_0", "precision_1", "recall_1",
                    "f1_1", "accuracy", "macro_f1"]].rename(columns={
        "precision_0": "Survived_Precision", "recall_0": "Survived_Recall", "f1_0": "Survived_F1",
        "precision_1": "Died_Precision", "recall_1": "Died_Recall", "f1_1": "Died_F1",
        "accuracy": "Accuracy", "macro_f1": "Macro-F1"})
    save_table(per_class, "q2c_per_class",
               "Per-class precision, recall and F1 on validation, at the tuned threshold and at 0.5. "
               "Survived: 1,349 patients; died: 472.",
               size=r"\scriptsize", midrule_after=[0, 2, 4, 6])
    conf = pc[["Model", "Threshold", "tn", "fp", "fn", "tp"]].rename(columns={
        "tn": "TN_survived, predicted survived", "fp": "FP_survived, predicted died",
        "fn": "FN_died, predicted survived", "tp": "TP_died, predicted died"})
    save_table(conf, "q2c_confusion",
               "Validation confusion matrices (counts), positive class = died. Each row lists the four "
               "cells of one 2 $\\times$ 2 matrix.", size=r"\small", midrule_after=[0, 2, 4, 6])

    figure(yv, probs, selected)
    pd.set_option("display.width", 250)
    print(res.drop(columns=["cv_macro_f1_mean", "cv_macro_f1_sd"]).round(3).to_string(index=False))


def figure(y: np.ndarray, probs: dict, selected: dict) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.9))
    fams = ["lr", "knn", "catnb", "gnb"]
    styles = {"lr": "-", "knn": "-", "catnb": "-", "gnb": "--"}
    colours = {"lr": plotting.SERIES[0], "knn": plotting.SERIES[1], "catnb": plotting.SERIES[2],
               "gnb": plotting.SERIES[2]}
    for fam in fams:
        p = probs[fam]
        fpr, tpr, thr_r = roc_curve(y, p)
        prec, rec, thr_p = precision_recall_curve(y, p)
        lw = 1.6
        a1.plot(fpr, tpr, color=colours[fam], ls=styles[fam], lw=lw,
                label=f"{FAMILY_LABEL[fam]} ({roc_auc_score(y, p):.3f})")
        a2.plot(rec, prec, color=colours[fam], ls=styles[fam], lw=lw,
                label=f"{FAMILY_LABEL[fam]} ({average_precision_score(y, p):.3f})")
        # operating point at the frozen threshold
        pred = p >= selected[fam]["threshold"]
        tp = (pred & (y == 1)).sum(); fp = (pred & (y == 0)).sum()
        a1.plot(fp / (y == 0).sum(), tp / (y == 1).sum(), "o", color=colours[fam], ms=6, mec="white", mew=1)
        a2.plot(tp / (y == 1).sum(), tp / max(pred.sum(), 1), "o", color=colours[fam], ms=6, mec="white", mew=1)
    a1.plot([0, 1], [0, 1], color=plotting.TEXT_2, lw=1, ls=":", label="dummy / random (0.500)")
    a2.axhline(y.mean(), color=plotting.TEXT_2, lw=1, ls=":", label=f"dummy / random ({y.mean():.3f})")
    a1.set(xlabel="False positive rate (1 - specificity)", ylabel="True positive rate (recall, died)",
           title="ROC curve (ROC-AUC)", xlim=(0, 1), ylim=(0, 1.01))
    a2.set(xlabel="Recall (died)", ylabel="Precision (died)", title="Precision-recall curve (PR-AUC)",
           xlim=(0, 1), ylim=(0, 1.01))
    a1.legend(loc="lower right", fontsize=7); a2.legend(loc="upper right", fontsize=7)
    for a in (a1, a2):
        a.set_aspect("equal")
    fig.text(0.5, -0.02, "Dots: operating point at each model's frozen threshold.", ha="center",
             fontsize=8, color=plotting.TEXT_2)
    fig.tight_layout()
    plotting.save(fig, "q2c_roc_pr")


if __name__ == "__main__":
    main()
