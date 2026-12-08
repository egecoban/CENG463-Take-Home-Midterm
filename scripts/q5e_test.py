"""Q5e -- one-shot evaluation of the frozen SUPPORT2 candidates on the locked test partition (D-66, D-67).

Run ONCE. Order of operations:
  1. Refuse to run if results/q5e_test.json or results/q5e_test.opened exists (run-once guard; the
     marker is written just before the test is loaded, so a crash after loading still blocks a re-run).
  2. Verify the SHA-256 of q2_selected.json, q4_selected.json and q5_selection_rule.json against the
     locks below and check that the rule's frozen candidates equal the Q2 / Q4 selections. None of
     these files is written by this script.
  3. Fit the six candidates and the majority-class dummy on the training partition only (D-20, no
     refit on train + validation) and assert that the validation predictions equal q5_val.csv.
  4. Open the test partition (the only test access of SUPPORT2) and score every model at its frozen
     threshold and, as extra information, at 0.5. Nothing is selected, tuned or changed here: the
     decision tree was selected beforehand by the frozen Q5d rule.

Outputs: results/tables/q5e_test_metrics.{csv,tex}, q5e_test_confusion.{csv,tex}, q5e_test_metrics_full.csv
         results/figures/q5e_test_comparison.{pdf,png}
         results/predictions/q5e_test.csv; results/q5e_test.json
Run:  python -m scripts.q5e_test
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.q2c_evaluate import metrics_at
from scripts.q5c_bootstrap import B, CHUNK, PAIRS, SEED, WeightedScorer, counts
from src import config, plotting
from src.candidates import CANDIDATES, LABEL, SHORT, frozen, make_candidate
from src.classifiers import make_model as make_q2_model
from src.support2 import CATEGORICAL, cv_splits, load_partition
from src.tables import save_json, save_table

LOCKS = {"q2_selected.json": "fea644cf8ba01da3cd14e003b03ffaa07e7b9291ff22395aac5d1d106d73adb0",
         "q4_selected.json": "700b99675b0c63e925cdac9b8ccd411e1bca3056f8c27d5c6db31303b964afaf",
         "q5_selection_rule.json": "34be2719aef0ba7c3bdfe50bb1725a037aecc2583935306948dea81c283b0e8f"}
SELECTED = "tree"                                   # fixed by the frozen Q5d rule (D-66)
MODELS = CANDIDATES + ["dummy"]
PRED_DIR = config.RESULTS / "predictions"
OUT_JSON = config.RESULTS / "q5e_test.json"
OPENED_MARKER = config.RESULTS / "q5e_test.opened"   # written just before the test is loaded


def threshold_metrics(y, p, t) -> dict:
    m = metrics_at(y, p, t)
    return {k: m[k] for k in ("macro_f1", "accuracy", "recall_1", "precision_1", "recall_0", "precision_0",
                              "f1_0", "f1_1", "tn", "fp", "fn", "tp")}


def all_metrics(y, p, t) -> dict:
    out = dict(threshold_metrics(y, p, t))
    out["macro_f1_at_0.5"] = metrics_at(y, p, 0.5)["macro_f1"]
    out["roc_auc"] = roc_auc_score(y, p)
    out["pr_auc"] = average_precision_score(y, p)
    return out


def main() -> None:
    # ---- 1-2. guard and locks ----------------------------------------------------------------------
    if OUT_JSON.exists() or OPENED_MARKER.exists():
        raise RuntimeError("q5e_test.json / q5e_test.opened exists: the test partition has already been opened.")
    sha = {name: hashlib.sha256((config.RESULTS / name).read_bytes()).hexdigest() for name in LOCKS}
    if sha != LOCKS:
        raise RuntimeError(f"locked file changed: {sha}")
    rule = json.loads((config.RESULTS / "q5_selection_rule.json").read_text())
    fr = frozen()
    assert rule["selected"] == SELECTED and rule["test_partition_opened"] is False
    for f in CANDIDATES:
        assert rule["candidates_frozen"][f]["params"] == fr[f]["params"], f
        assert rule["candidates_frozen"][f]["threshold"] == fr[f]["threshold"], f
    thr = {f: fr[f]["threshold"] for f in CANDIDATES} | {"dummy": 0.5}

    # ---- 3. train-only fits, validation reproduction ------------------------------------------------
    X, y = load_partition("train")
    V, yv_s = load_partition("val")
    ytr, yv = y.to_numpy(), yv_s.to_numpy()
    models = {f: make_candidate(f, fr[f]["params"]).fit(X, y) for f in CANDIDATES}
    models["dummy"] = make_q2_model("dummy", {}).fit(X, y)
    saved_val = pd.read_csv(PRED_DIR / "q5_val.csv")
    q2_val = pd.read_csv(PRED_DIR / "q2_val.csv")
    assert (saved_val.y.to_numpy() == yv).all() and (q2_val.y.to_numpy() == yv).all()
    pv = {f: models[f].predict_proba(V)[:, 1] for f in MODELS}
    val_diff = {f: float(np.max(np.abs(pv[f] - (saved_val[f] if f != "dummy" else q2_val["dummy"]).to_numpy())))
                for f in MODELS}
    assert all(d < 1e-12 for d in val_diff.values()), val_diff

    # CV and validation rows (train / validation only, checked before the test is opened): fold mean
    # and SD of every metric from the stored OOF probabilities at the frozen threshold
    oof = pd.read_csv(PRED_DIR / "q5_oof.csv")
    q2_oof = pd.read_csv(PRED_DIR / "q2_oof.csv")
    assert (oof.y.to_numpy() == ytr).all() and (q2_oof.y.to_numpy() == ytr).all()
    folds = cv_splits()
    rows = []
    for f in MODELS:
        po = (oof[f] if f != "dummy" else q2_oof["dummy"]).to_numpy()
        fm = pd.DataFrame([all_metrics(ytr[h], po[h], thr[f]) for _, h in folds])
        rows.append({"family": f, "split": "cv", **{k: fm[k].mean() for k in fm.columns},
                     **{f"{k}_sd": fm[k].std(ddof=1) for k in fm.columns}})
        rows.append({"family": f, "split": "validation", **all_metrics(yv, pv[f], thr[f])})
    q5a = pd.read_csv(config.TABLES / "q5a_candidates_full.csv").set_index("family")
    for r in rows:                                          # CV rows equal Q5a
        if r["split"] == "cv" and r["family"] in CANDIDATES:
            assert abs(r["macro_f1"] - q5a.loc[r["family"], "cv_macro_f1_mean"]) < 1e-12
            assert abs(r["roc_auc_sd"] - q5a.loc[r["family"], "cv_roc_auc_sd"]) < 1e-12

    # ---- 4. the one test access ----------------------------------------------------------------------
    opened_at = dt.datetime.now().isoformat(timespec="seconds")
    OPENED_MARKER.write_text(f"SUPPORT2 test partition opened by scripts/q5e_test.py at {opened_at}\n")
    T, yt_s = load_partition("test", allow_test=True)
    yt = yt_s.to_numpy()
    unseen = {c: int((~T[c].isin(set(X[c].dropna())) & T[c].notna()).sum()) for c in CATEGORICAL}
    pt = {f: models[f].predict_proba(T)[:, 1] for f in MODELS}
    pd.DataFrame({"row": np.arange(len(yt)), "y": yt, **pt}).to_csv(PRED_DIR / "q5e_test.csv", index=False)
    rows += [{"family": f, "split": "test", **all_metrics(yt, pt[f], thr[f])} for f in MODELS]
    full = pd.DataFrame(rows)
    full.insert(1, "threshold", full.family.map(thr))
    full.to_csv(config.TABLES / "q5e_test_metrics_full.csv", index=False)

    # ---- bootstrap intervals on test (reported only) ------------------------------------------------
    n = len(yt)
    scorers = {f: WeightedScorer(yt, pt[f], thr[f]) for f in CANDIDATES}
    reps = {f: {k: np.empty(B) for k in ("macro_f1", "roc_auc", "pr_auc")} for f in CANDIDATES}
    for c in range(B // CHUNK):
        _, w = counts(np.random.default_rng([SEED, c]), n, CHUNK)
        for f in CANDIDATES:
            for k, v in scorers[f](w).items():
                reps[f][k][c * CHUNK:(c + 1) * CHUNK] = v
    ci_model = {f: {k: [float(x) for x in np.quantile(reps[f][k], [0.025, 0.975])] for k in reps[f]}
                for f in CANDIDATES}
    ci_pair = {}
    for a, b in PAIRS:
        for k in ("macro_f1", "roc_auc", "pr_auc"):
            est = full[(full.family == a) & (full.split == "test")][k].iloc[0] - \
                  full[(full.family == b) & (full.split == "test")][k].iloc[0]
            lo, hi = np.quantile(reps[a][k] - reps[b][k], [0.025, 0.975])
            ci_pair[f"{a}-{b}:{k}"] = {"estimate": float(est), "lo": float(lo), "hi": float(hi)}

    # ---- tables -------------------------------------------------------------------------------------
    name = lambda f: (LABEL[f] + " (selected)") if f == SELECTED else ("Majority-class dummy" if f == "dummy" else LABEL[f])
    split_lab = {"cv": "CV (5 folds)", "validation": "Validation", "test": "Test"}

    def cell(r, k):
        if r.split == "cv":
            return f"{r[k]:.3f} $\\pm$ {r[k + '_sd']:.3f}"
        return f"{r[k]:.3f}"

    cols = [("macro_f1", "Macro-F1"), ("macro_f1_at_0.5", "Macro-F1_at 0.5"), ("accuracy", "Accuracy"),
            ("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("recall_1", "Recall_(died)"),
            ("precision_1", "Precision_(died)")]
    trows, midrules = [], []
    for i, f in enumerate(MODELS):
        for s in ("cv", "validation", "test"):
            r = full[(full.family == f) & (full.split == s)].iloc[0]
            trows.append({"Model": name(f) if s == "cv" else "", "Thr.": f"{thr[f]:.2f}" if s == "cv" else "",
                          "Data": split_lab[s], **{lab: cell(r, k) for k, lab in cols}})
        if i < len(MODELS) - 1:
            midrules.append(len(trows) - 1)                # 0-based position of the block's last row
    save_table(pd.DataFrame(trows), "q5e_test_metrics",
               f"Final evaluation of the frozen SUPPORT2 candidates. CV: mean $\\pm$ SD over the 5 training "
               f"folds (OOF probabilities); validation (n = {len(yv):,}) and the one-shot test (n = {len(yt):,}): "
               "models fitted once on the training partition, no refit. Threshold metrics at each model's "
               "frozen threshold (Thr.); Macro-F1 at 0.5 for reference. CV threshold metrics are optimistic: the "
               "thresholds were tuned on the same pooled OOF probabilities. The decision tree was selected by the "
               "frozen Q5d rule before the test partition was opened. The dummy always predicts `survived'.",
               raw_cols=[lab for _, lab in cols], size=r"\scriptsize", col_format="lll" + "r" * len(cols),
               midrule_after=midrules)

    crow = []
    for f in MODELS:
        r = full[(full.family == f) & (full.split == "test")].iloc[0]
        crow.append({"Model": name(f), "TN": int(r.tn), "FP": int(r.fp), "FN": int(r.fn), "TP": int(r.tp),
                     "Precision_survived": r.precision_0, "Recall_survived": r.recall_0, "F1_survived": r.f1_0,
                     "Precision_died": r.precision_1, "Recall_died": r.recall_1, "F1_died": r.f1_1})
    save_table(pd.DataFrame(crow), "q5e_test_confusion",
               f"Test confusion matrices (n = {len(yt):,}; {int(yt.sum())} deaths) and per-class precision, "
               "recall and F1 at the frozen thresholds. Rows of each 2$\\times$2 matrix: true class; TN / FP "
               "= survivors predicted survived / died, FN / TP = deaths predicted survived / died.",
               size=r"\scriptsize", col_format="lrrrrrrrrrr")

    # ---- figure ---------------------------------------------------------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    style = {"cv": (plotting.SERIES[0], "o", -0.22, "CV (mean $\\pm$ SD)"),
             "validation": (plotting.SERIES[1], "D", 0.0, "validation"),
             "test": (plotting.SERIES[2], "s", 0.22, "test (95% bootstrap CI)")}
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), gridspec_kw={"wspace": 0.28})
    x = np.arange(len(CANDIDATES))
    for ax, (k, lab) in zip(axes, [("macro_f1", "Macro-F1 (frozen threshold)"), ("roc_auc", "ROC-AUC"),
                                   ("pr_auc", "PR-AUC")]):
        ax.axvspan(CANDIDATES.index(SELECTED) - 0.45, CANDIDATES.index(SELECTED) + 0.45, color=plotting.GRID,
                   alpha=0.6, lw=0, zorder=0)
        for s, (col, mk, off, slab) in style.items():
            sub = full[full.split == s].set_index("family").loc[CANDIDATES]
            m = sub[k].to_numpy()
            if s == "cv":
                err = sub[k + "_sd"].to_numpy()
                ax.errorbar(x + off, m, yerr=err, fmt=mk, color=col, ms=5.5, capsize=3, lw=1.3, label=slab)
            elif s == "test":
                lo = np.array([ci_model[f][k][0] for f in CANDIDATES]); hi = np.array([ci_model[f][k][1] for f in CANDIDATES])
                ax.errorbar(x + off, m, yerr=[np.clip(m - lo, 0, None), np.clip(hi - m, 0, None)], fmt=mk, color=col, ms=5.5, capsize=3, lw=1.3,
                            label=slab)
            else:
                ax.plot(x + off, m, mk, color=col, ms=5.5, label=slab)
        ax.set_xticks(x, [SHORT[f] for f in CANDIDATES], fontsize=8)
        ax.set_title(lab, fontsize=9)
        ax.grid(axis="x", visible=False)
    axes[0].annotate("selected", (CANDIDATES.index(SELECTED), axes[0].get_ylim()[1]), xytext=(0, -10),
                     textcoords="offset points", ha="center", fontsize=7, color=plotting.TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    order = [labels.index(style[s][3]) for s in ("cv", "validation", "test")]
    handles, labels = [handles[i] for i in order], [labels[i] for i in order]
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.1, top=0.82)
    plotting.save(fig, "q5e_test_comparison")

    # ---- record -------------------------------------------------------------------------------------
    test = full[full.split == "test"].set_index("family")
    test = test.drop(columns=[c for c in test.columns if c.endswith("_sd")])
    for c in ("tn", "fp", "fn", "tp"):
        test[c] = test[c].astype(int)
    summary = {
        "test_opened_at": opened_at, "test_accesses_in_this_run": 1, "n_test": int(len(yt)),
        "test_death_rate": float(yt.mean()), "locked_sha256_verified": sha,
        "validation_max_abs_diff_vs_q5_val": val_diff, "unseen_category_levels_in_test": unseen,
        "selected": SELECTED, "selected_test": test.loc[SELECTED].to_dict(),
        "test_metrics": test.to_dict(orient="index"), "opened_marker": OPENED_MARKER.name,
        "test_bootstrap_ci_95_percentile": {"B": B, "seed_rule": "default_rng([463, chunk]), 20 chunks of 500",
                                            "models": ci_model, "pairs": ci_pair},
        "test_rank_by_macro_f1": list(test.loc[CANDIDATES].macro_f1.sort_values(ascending=False).index),
        "note": "train-only fits (D-20); frozen thresholds; nothing tuned or selected after the test was opened",
    }
    save_json(summary, "q5e_test")
    pd.set_option("display.width", 250)
    print(full[["family", "split", "threshold", "macro_f1", "macro_f1_at_0.5", "accuracy", "roc_auc", "pr_auc",
                "recall_1", "precision_1"]].round(4).to_string(index=False))
    print(json.dumps({"unseen": unseen, "pairs": ci_pair, "models": ci_model}, indent=1))


if __name__ == "__main__":
    main()
