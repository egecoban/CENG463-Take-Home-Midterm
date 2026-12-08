"""Q4a -- tuning of the four tree-based classifiers on the stored 5 training folds (D-57 ... D-60).

Same protocol as Q2b: the whole pipeline (median imputation + missing indicators + one-hot, no
scaling; 49 columns) is refitted on the 4 fitting folds and predicts the 5th; the pooled out-of-fold
(OOF) probabilities give each configuration's best Macro-F1 threshold (0.01 ... 0.99, ties -> closest
to 0.5). Selection per family: OOF Macro-F1 at that threshold, tie-break OOF PR-AUC.
The Q2 logistic regression is NOT re-tuned: it is the frozen Q2 model (normal-value imputation,
C = 1, threshold 0.42) and serves as the non-tree reference.

Ensemble size: every forest / boosting run is fitted once per fold at the largest size and read off
at smaller sizes (src.trees.staged_positive_proba); only the sizes in SELECT_N are selectable, the
others (CURVE_N) are kept for the Q4c / Q4d complexity curves. Training-fold scores (in-sample, on
the 4 fitting folds) are stored next to the held-out scores for the over/underfitting analysis.

Checks: the selected configurations are refitted as plain Pipelines (exact n_estimators) and must
reproduce the read-off OOF probabilities; a finer threshold grid (step 0.001) is run as a
diagnostic for AdaBoost (compressed probabilities) and for each selected model; selected values on
the border of a grid are probed beyond it (diagnostic only, never selectable).
Only the training partition is read.

Outputs: results/tables/q4a_grid_results.csv (every configuration x ensemble size),
         q4a_comparison.{csv,tex}, q4a_threshold_resolution.{csv,tex}, q4a_edge_check.{csv,tex}
         results/predictions/q4_oof.csv; results/q4_selected.json
Run:  python -m scripts.q4a_tune
"""
from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.q2b_tune import fold_metrics
from src import config
from src.classifiers import THRESHOLDS, best_threshold, macro_f1_curve
from src.classifiers import GRIDS as Q2_GRIDS
from src.classifiers import describe as describe_q2
from src.classifiers import make_model as make_q2_model
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table
from src.trees import (BASE_GRIDS, CURVE_N, FAMILIES, FAMILY_LABEL, N_MAX, SELECT_N, describe,
                       make_classifier, make_model, preprocessor, staged_positive_proba)

PRED_DIR = config.RESULTS / "predictions"
I05 = int(np.argmin(np.abs(THRESHOLDS - 0.5)))
FINE = np.round(np.arange(0.001, 1.0, 0.001), 3)


def run_fold(family: str, base: dict, fit_idx, held_idx, X, y, curve_n, n_max=None) -> dict:
    """Fit one base configuration on the fitting folds; held-out probabilities and training-fold
    scores for every ensemble size in curve_n."""
    yf = y.iloc[fit_idx].to_numpy()
    pre = preprocessor().fit(X.iloc[fit_idx])
    Zf, Zh = pre.transform(X.iloc[fit_idx]), pre.transform(X.iloc[held_idx])
    params = dict(base) if n_max is None else {**base, "n_estimators": n_max}
    t0 = time.perf_counter()
    clf = make_classifier(family, params).fit(Zf, yf)
    secs = time.perf_counter() - t0
    if family == "tree":
        held = {None: clf.predict_proba(Zh)[:, 1]}
        train = {None: clf.predict_proba(Zf)[:, 1]}
        extra = {"n_leaves": clf.get_n_leaves(), "depth": clf.get_depth()}
    else:
        held = staged_positive_proba(clf, Zh, curve_n)
        train = staged_positive_proba(clf, Zf, curve_n)
        extra = {}
    train_scores = {n: (roc_auc_score(yf, p), macro_f1_curve(yf, p)) for n, p in train.items()}
    return {"held": held, "train": train_scores, "seconds": secs, **extra}


def aggregate(family: str, base_id: int, base: dict, fold_out: list, y: np.ndarray, folds,
              curve_n, select_n) -> tuple[list[dict], dict]:
    """Pooled-OOF metrics for each ensemble size; returns rows and {n: OOF probability}."""
    rows, probs = [], {}
    for n in curve_n:
        if any(n not in fo["held"] for fo in fold_out):          # boosting run stopped early
            continue
        p = np.empty(len(y))
        for (_, h), fo in zip(folds, fold_out):
            p[h] = fo["held"][n]
        t, f1_t = best_threshold(y, p)
        i = int(np.argmin(np.abs(THRESHOLDS - t)))
        row = {"family": family, "base_id": base_id, "n_estimators": n,
               **{f"param_{k}": v for k, v in base.items()},
               "selectable": n in select_n,
               "oof_macro_f1_best_t": f1_t, "threshold": t,
               "oof_macro_f1_at_0.5": float(macro_f1_curve(y, p)[I05]),
               "oof_roc_auc": roc_auc_score(y, p), "oof_pr_auc": average_precision_score(y, p),
               **fold_metrics(y, p, folds, t),
               "train_roc_auc_mean": float(np.mean([fo["train"][n][0] for fo in fold_out])),
               "train_macro_f1_at_t_mean": float(np.mean([fo["train"][n][1][i] for fo in fold_out])),
               "fit_seconds_mean": float(np.mean([fo["seconds"] for fo in fold_out]))}
        if family == "tree":
            row["n_leaves_mean"] = float(np.mean([fo["n_leaves"] for fo in fold_out]))
            row["depth_mean"] = float(np.mean([fo["depth"] for fo in fold_out]))
        rows.append(row)
        probs[n] = p
    return rows, probs


def run_family_grid(family: str, bases: list[dict], X, y, folds, curve_n, select_n, n_max=None):
    jobs = [(b, k) for b in range(len(bases)) for k in range(len(folds))]
    out = Parallel(n_jobs=-1)(delayed(run_fold)(family, bases[b], folds[k][0], folds[k][1], X, y,
                                                curve_n, n_max) for b, k in jobs)
    rows, probs = [], {}
    yv = y.to_numpy()
    for b in range(len(bases)):
        fo = [out[i] for i, (bb, _) in enumerate(jobs) if bb == b]
        r, p = aggregate(family, b, bases[b], fo, yv, folds, curve_n, select_n)
        rows += r
        probs.update({(b, n): v for n, v in p.items()})
    return rows, probs


def full_params(family: str, row) -> dict:
    base = BASE_GRIDS[family][int(row.base_id)]
    return dict(base) if family == "tree" else {**base, "n_estimators": int(row.n_estimators)}


def refit_oof(family: str, params: dict, X, y, folds) -> np.ndarray:
    """Plain Pipeline (exact n_estimators) refitted in every fold -> OOF probability."""
    p = np.empty(len(y))
    for f, h in folds:
        p[h] = make_model(family, params).fit(X.iloc[f], y.iloc[f]).predict_proba(X.iloc[h])[:, 1]
    return p


def fine_threshold(y, p) -> tuple[float, float]:
    """Best Macro-F1 on the 0.001 grid (ties -> closest to 0.5)."""
    yb = np.asarray(y).astype(bool)
    pred = p[None, :] >= FINE[:, None]
    tp = (pred & yb).sum(1); fp = (pred & ~yb).sum(1); fn = (~pred & yb).sum(1); tn = (~pred & ~yb).sum(1)
    f = (2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fn + fp, 1)) / 2
    cand = np.where(np.isclose(f, f.max()))[0]
    i = cand[np.argmin(np.abs(FINE[cand] - 0.5))]
    return float(FINE[i]), float(f[i])


# values tried beyond a grid border (natural bounds -- depth unlimited, leaf 1, alpha 0 -- excluded)
EDGE = {("tree", "max_depth"): ([1], []), ("tree", "min_samples_leaf"): ([], [120, 160]),
        ("tree", "ccp_alpha"): ([], [0.03, 0.05]),
        ("rf", "max_depth"): ([3], []), ("rf", "min_samples_leaf"): ([], [40, 80]),
        ("rf", "n_estimators"): ([], [750, 1000]),
        ("ada", "max_depth"): ([], [3]), ("ada", "learning_rate"): ([0.02], [1.5, 2.0]),
        ("ada", "n_estimators"): ([], [1500, 2000]),
        ("gb", "max_depth"): ([1], [5, 6]), ("gb", "learning_rate"): ([0.005], [0.3, 0.5]),
        ("gb", "n_estimators"): ([], [1500, 2000])}


def edge_check(selected: dict, X, y, folds) -> pd.DataFrame:
    rows = []
    yv = y.to_numpy()
    for (fam, name), (below, above) in EDGE.items():
        if name == "n_estimators":
            values = SELECT_N[fam]
        else:
            values = sorted({b[name] for b in BASE_GRIDS[fam] if b[name] is not None})
        v = selected[fam]["params"][name]
        if v is None or v not in (values[0], values[-1]):
            continue
        for new in (below if v == values[0] else above):
            if name == "n_estimators":
                base = {k: x for k, x in selected[fam]["params"].items() if k != "n_estimators"}
                rr, _ = run_family_grid(fam, [base], X, y, folds, [new], [new], n_max=new)
            else:
                prm = {**selected[fam]["params"], name: new}
                base = {k: x for k, x in prm.items() if k != "n_estimators"}
                n = prm.get("n_estimators")
                rr, _ = run_family_grid(fam, [base], X, y, folds, [n], [n], n_max=n)
            r = rr[0]
            rows.append({"Model": FAMILY_LABEL[fam], "Parameter": name, "Selected value": str(v),
                         "Value beyond grid": str(new), "OOF_Macro-F1": r["oof_macro_f1_best_t"],
                         "Threshold": f"{r['threshold']:.2f}", "OOF_PR-AUC": r["oof_pr_auc"],
                         "Selected_OOF Macro-F1": selected[fam]["oof_macro_f1"]})
    return pd.DataFrame(rows)


def main() -> None:
    X, y = load_partition("train")
    folds = cv_splits()
    yv = y.to_numpy()
    t_all = time.perf_counter()

    rows, probs = [], {}
    for fam in FAMILIES:
        t0 = time.perf_counter()
        r, p = run_family_grid(fam, BASE_GRIDS[fam], X, y, folds, CURVE_N[fam], SELECT_N[fam],
                               n_max=N_MAX.get(fam))
        rows += r
        probs.update({(fam, b, n): v for (b, n), v in p.items()})
        print(f"{fam}: {len(BASE_GRIDS[fam])} base configs, {time.perf_counter() - t0:.0f} s", flush=True)
    grid = pd.DataFrame(rows)

    # ---- selection (Q2b protocol) --------------------------------------------------------------
    selected, oof_cols = {}, {"row": np.arange(len(y)), "y": yv}
    grid["selected"] = False
    refit_check = {}
    for fam in FAMILIES:
        g = grid[(grid.family == fam) & grid.selectable]
        best = g.sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0]
        params = full_params(fam, best)
        n_key = None if fam == "tree" else int(best.n_estimators)
        p_read = probs[(fam, int(best.base_id), n_key)]
        p_exact = refit_oof(fam, params, X, y, folds)
        diff = float(np.max(np.abs(p_exact - p_read)))
        t_exact, f1_exact = best_threshold(yv, p_exact)
        refit_check[fam] = {"max_abs_diff": diff, "threshold_equal": bool(t_exact == best.threshold),
                            "macro_f1_diff": float(abs(f1_exact - best.oof_macro_f1_best_t))}
        assert diff < 1e-12 and t_exact == best.threshold, (fam, refit_check[fam])
        grid.loc[best.name, "selected"] = True
        selected[fam] = {"base_id": int(best.base_id), "params": params, "threshold": float(best.threshold),
                         "oof_macro_f1": float(best.oof_macro_f1_best_t), "oof_pr_auc": float(best.oof_pr_auc),
                         "oof_roc_auc": float(best.oof_roc_auc), "n_configs": len(g),
                         "description": describe(fam, params)}
        oof_cols[fam] = p_exact

    # frozen Q2 logistic regression (reference; not re-tuned)
    q2_path = config.RESULTS / "q2_selected.json"
    q2 = json.loads(q2_path.read_text())["lr"]
    q2_oof = pd.read_csv(PRED_DIR / "q2_oof.csv")
    assert (q2_oof.y.to_numpy() == yv).all()
    oof_cols["lr"] = q2_oof.lr.to_numpy()
    lr_train_auc = []
    for f, h in folds:
        m = make_q2_model("lr", q2["params"]).fit(X.iloc[f], y.iloc[f])
        lr_train_auc.append(roc_auc_score(y.iloc[f], m.predict_proba(X.iloc[f])[:, 1]))
    selected["lr"] = {"frozen_from": "q2_selected.json",
                      "q2_selected_sha256": hashlib.sha256(q2_path.read_bytes()).hexdigest(),
                      "params": q2["params"], "threshold": q2["threshold"], "oof_macro_f1": q2["oof_macro_f1"],
                      "oof_pr_auc": q2["oof_pr_auc"], "oof_roc_auc": q2["oof_roc_auc"],
                      "train_roc_auc_mean": float(np.mean(lr_train_auc)),
                      "note": "normal-value imputation and scaling (Q2); the tree models use median "
                              "imputation without scaling"}

    grid.to_csv(config.TABLES / "q4a_grid_results.csv", index=False)
    pd.DataFrame(oof_cols).to_csv(PRED_DIR / "q4_oof.csv", index=False)

    # ---- threshold resolution diagnostic ---------------------------------------------------------
    thr_rows = []
    ada_top = grid[(grid.family == "ada") & grid.selectable].sort_values(
        ["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).head(5)
    cand = [("ada", r) for _, r in ada_top.iterrows()] + \
           [(f, grid[(grid.family == f) & grid.selected].iloc[0]) for f in FAMILIES if f != "ada"]
    for fam, r in cand:
        n_key = None if fam == "tree" else int(r.n_estimators)
        p = probs[(fam, int(r.base_id), n_key)]
        tf, f1f = fine_threshold(yv, p)
        thr_rows.append({"Model": FAMILY_LABEL[fam], "Configuration": describe(fam, full_params(fam, r)),
                         "Selected": bool(r.selected), "Probability_range": f"{p.min():.3f}--{p.max():.3f}",
                         "Threshold_0.01 grid": f"{r.threshold:.2f}", "Macro-F1_0.01 grid": r.oof_macro_f1_best_t,
                         "Threshold_0.001 grid": f"{tf:.3f}", "Macro-F1_0.001 grid": f1f,
                         "Gain": f1f - r.oof_macro_f1_best_t})
    thr = pd.DataFrame(thr_rows)
    save_table(thr, "q4a_threshold_resolution",
               "Threshold resolution diagnostic (training OOF; not used for selection). Best OOF "
               "Macro-F1 on the selection grid (step 0.01) and on a 10 times finer grid (step 0.001) "
               "for the five best AdaBoost configurations and the selected models of the other "
               "families. Probability range: smallest and largest pooled OOF probability.",
               digits=4, size=r"\scriptsize", col_format=r"l>{\raggedright\arraybackslash}p{4.2cm}lcrrrrr")

    edge = edge_check(selected, X, y, folds)
    if len(edge):
        save_table(edge, "q4a_edge_check",
                   "Edge check (diagnostic, not selectable): values beyond the grid border for a "
                   "selected hyper-parameter that lies on that border; other settings as selected.",
                   digits=4, size=r"\small", col_format="llllrrrr")
    else:
        save_table(pd.DataFrame({"Note": ["no selected value lies on a grid border"]}), "q4a_edge_check",
                   "Edge check: no selected value lies on a non-natural grid border.", latex=False)

    # ---- comparison table --------------------------------------------------------------------------
    q2grid = pd.read_csv(config.TABLES / "q2b_grid_results.csv")
    lr_row = q2grid[(q2grid.family == "lr") & (q2grid.config_id == q2["config_id"])].iloc[0]
    comp = []
    for fam in FAMILIES + ["lr"]:
        if fam == "lr":
            r, tr_auc = lr_row, selected["lr"]["train_roc_auc_mean"]
            desc = f"frozen Q2 model: {describe_q2('lr', q2['params'])}, scaled"
            n_cfg = f"-- (Q2: {len(Q2_GRIDS['lr'])})"
        else:
            r = grid[(grid.family == fam) & grid.selected].iloc[0]
            desc, n_cfg, tr_auc = selected[fam]["description"], f"{selected[fam]['n_configs']:,}", r.train_roc_auc_mean
        comp.append({"Model": FAMILY_LABEL[fam], "Configs": n_cfg, "Selected configuration": desc,
                     "Threshold": f"{r.threshold:.2f}", "OOF_Macro-F1": r.oof_macro_f1_best_t,
                     "Fold_Macro-F1": f"{r.fold_macro_f1_mean:.3f} $\\pm$ {r.fold_macro_f1_sd:.3f}",
                     "OOF_Macro-F1_at 0.5": r["oof_macro_f1_at_0.5"], "OOF_ROC-AUC": r.oof_roc_auc,
                     "OOF_PR-AUC": r.oof_pr_auc, "Train-fold_ROC-AUC": tr_auc})
    comp = pd.DataFrame(comp)
    save_table(comp, "q4a_comparison",
               "Q4a tuning on the training partition (stored 5 folds, pipeline refitted in every fold; "
               "tree models: median imputation + missing indicators + one-hot, no scaling, 49 columns). "
               "Selected configuration per family: highest OOF Macro-F1 at its own OOF threshold, "
               "tie-break OOF PR-AUC (Q2b protocol). Configs: selectable configurations (ensemble sizes "
               "counted separately). Fold Macro-F1: mean $\\pm$ SD over the 5 folds at that threshold. "
               "Train-fold ROC-AUC: in-sample score on the 4 fitting folds, mean over folds. The logistic "
               "regression is the frozen Q2 model, not re-tuned.",
               col_format=r"lr>{\raggedright\arraybackslash}p{4.4cm}rrrrrrr", size=r"\scriptsize",
               raw_cols=["Fold_Macro-F1"], midrule_after=[3])

    save_json({"selected": selected, "refit_check": refit_check,
               "preprocessing": "build_preprocessor(MAIN, imputation='median', scale=False): 49 columns",
               "selection": "pooled OOF Macro-F1 at own threshold (0.01 grid), tie-break OOF PR-AUC",
               "grid_sizes": {f: int((grid.family == f).sum()) for f in FAMILIES},
               "selectable_sizes": {f: int(((grid.family == f) & grid.selectable).sum()) for f in FAMILIES},
               "threshold_resolution_max_gain": float(thr.Gain.max()),
               "threshold_resolution_flag_gt_0.005": bool((thr.Gain > 0.005).any()),
               "edge_check_rows": len(edge), "seconds": time.perf_counter() - t_all}, "q4a_summary")
    save_json(selected, "q4_selected")

    pd.set_option("display.width", 250)
    print(comp.drop(columns=["Selected configuration"]).round(4).to_string(index=False))
    print(json.dumps({k: v.get("description", "frozen Q2") for k, v in selected.items()}, indent=1))
    print(json.dumps(refit_check, indent=1))
    print(thr.round(4).to_string(index=False))
    print(edge.round(4).to_string(index=False) if len(edge) else "edge: none")


if __name__ == "__main__":
    main()
