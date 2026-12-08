"""Q4e -- validation comparison, cost and feature importance of the frozen Q4 models (D-61, D-62).

The four selected tree models (results/q4_selected.json) and the frozen Q2 logistic regression are
fitted once on the training partition and scored once on the validation partition, at their frozen
OOF thresholds and at 0.5. Nothing is selected or tuned here. The small interpretable tree of Q4b is
scored as an illustration (not a candidate).

Cost: single-core (n_jobs = 1) wall-clock time of the full-training fit and of predict_proba on the
1,821 validation patients, median of repeated runs; for the random forest also the parallel fit
(n_jobs = -1, all cores).

Importance:
  MDI     feature_importances_ of the four fitted tree models: the 49 encoded columns and their sum
          per raw feature (25; a lab = value + missing indicator, a category = its one-hot columns).
  Permutation  on the validation partition, every raw column permuted before the Pipeline (so the
          value and its missing indicator move together), n_repeats = 30, seed 463, for all five
          models; score drop in Macro-F1 at the frozen threshold and in ROC-AUC.
  Diagnostics for the MDI-vs-permutation comparison:
    * correlated pair crea / bun (Spearman 0.77): joint permutation vs the two single ones;
    * noise columns: the four selected tree models and the unpruned tree refitted with two pure-noise
      columns (continuous N(0,1) and binary) appended, to measure the MDI that noise receives;
    * the unpruned tree (max depth unlimited, min leaf 1, no pruning; selected criterion).

Outputs: results/tables/q4e_validation.{csv,tex}, q4e_cost.{csv,tex}, q4e_mdi.{csv,tex},
         q4e_permutation.{csv,tex}, q4e_mdi_vs_permutation.{csv,tex}, q4e_importance_full.csv
         results/figures/q4e_importance.{pdf,png}; results/predictions/q4_val.csv; results/q4e_summary.json
Run:  python -m scripts.q4e_evaluate
"""
from __future__ import annotations

import json
import os
import platform
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from scripts.q2c_evaluate import metrics_at
from src import config, plotting
from src.classifiers import make_model as make_q2_model
from src.support2 import load_partition
from src.tables import save_json, save_table
from src.trees import FAMILIES, FAMILY_LABEL, make_classifier, make_model, preprocessor

PRED_DIR = config.RESULTS / "predictions"
ORDER = FAMILIES + ["lr"]
N_REPEATS = 30
FIT_REPEATS = 5
PREDICT_REPEATS = 20


def model_for(fam: str, sel: dict, n_jobs: int = 1):
    if fam == "lr":
        return make_q2_model("lr", sel["lr"]["params"])
    return make_model(fam, sel[fam]["params"], n_jobs=n_jobs)


def raw_feature(col: str, raw: list[str]) -> str:
    """Raw column of an encoded column name such as num_ind__missing_adlp or cat__dzgroup_Coma."""
    c = col.split("__", 1)[1]
    if c.startswith("missing_"):
        return c[8:]
    if c in raw:
        return c
    return next(r for r in sorted(raw, key=len, reverse=True) if c.startswith(r + "_"))


def macro_f1_scorer(t: float):
    def score(est, X, y):
        return f1_score(y, (est.predict_proba(X)[:, 1] >= t).astype(int), average="macro")
    return score


def timing(fam, sel, X, y, V) -> dict:
    fit_s, pred_s = [], []
    m = None
    for _ in range(FIT_REPEATS):
        m = model_for(fam, sel)
        t0 = time.perf_counter(); m.fit(X, y); fit_s.append(time.perf_counter() - t0)
    for _ in range(PREDICT_REPEATS):
        t0 = time.perf_counter(); m.predict_proba(V); pred_s.append(time.perf_counter() - t0)
    out = {"fit_s": float(np.median(fit_s)), "fit_s_min": float(np.min(fit_s)), "fit_s_max": float(np.max(fit_s)),
           "predict_s": float(np.median(pred_s))}
    if fam == "rf":
        par = []
        for _ in range(FIT_REPEATS):
            mp = model_for(fam, sel, n_jobs=-1)
            t0 = time.perf_counter(); mp.fit(X, y); par.append(time.perf_counter() - t0)
        pp = []
        for _ in range(PREDICT_REPEATS):
            t0 = time.perf_counter(); mp.predict_proba(V); pp.append(time.perf_counter() - t0)
        out.update({"fit_s_parallel": float(np.median(par)), "predict_s_parallel": float(np.median(pp))})
    return out


def grouped_perm_drop(model, V, yv, cols, scorer, seed, n_repeats) -> np.ndarray:
    """Score drop when the columns in `cols` are permuted together (same row permutation)."""
    rng = np.random.RandomState(seed)
    base = scorer(model, V, yv)
    drops = []
    for _ in range(n_repeats):
        idx = rng.permutation(len(V))
        Vp = V.copy()
        Vp[cols] = V[cols].to_numpy()[idx]
        drops.append(base - scorer(model, Vp, yv))
    return np.asarray(drops)


def with_noise(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return df.assign(noise_continuous=rng.standard_normal(len(df)), noise_binary=rng.integers(0, 2, len(df)).astype(float))


def noise_model(fam: str, params: dict, raw: list[str]) -> Pipeline:
    pre = ColumnTransformer([("main", preprocessor(), raw),
                             ("noise", "passthrough", ["noise_continuous", "noise_binary"])])
    return Pipeline([("pre", pre), ("clf", make_classifier(fam, params))])


def importance_figure(full: pd.DataFrame) -> None:
    """Per tree model: each raw feature's MDI share (training fit) and permutation share (validation
    drop in ROC-AUC divided by the sum of the positive drops; negative drops shown as 0), on one
    common share axis. Rows: the 25 raw features in the order of the random forest's permutation drop."""
    import matplotlib.pyplot as plt
    plotting.setup()
    order = full.perm_roc_auc_rf.sort_values().index          # bottom -> top
    yy = np.arange(len(order))
    fams = FAMILIES + ["deep_tree"]
    fig, axes = plt.subplots(1, len(fams), figsize=(13.5, 5.4), sharey=True)
    for ax, fam in zip(axes, fams):
        md = full.loc[order, f"mdi_{fam}"].to_numpy()
        pa = full.loc[order, f"perm_roc_auc_{fam}"].clip(lower=0)
        ps = (pa / pa.sum()).to_numpy()
        ax.hlines(yy, np.minimum(md, ps), np.maximum(md, ps), color=plotting.GRID, lw=2.2, zorder=1)
        ax.plot(md, yy, "o", ms=4.5, color=plotting.SERIES[0], label="MDI share (training)", zorder=3)
        ax.plot(ps, yy, "o", ms=4.5, color=plotting.SERIES[1], label="permutation share (validation)", zorder=3)
        ax.set_title("Unpruned tree" if fam == "deep_tree" else FAMILY_LABEL[fam])
        ax.set_xlabel("share of total importance")
        ax.set_xlim(left=-0.01)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(yy, [f"{f} ({int(full.loc[f, 'n_unique_train']):,})" for f in order], fontsize=7)
    axes[0].set_ylim(-0.7, len(order) - 0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04), fontsize=8)
    fig.text(0.01, 0.995, "feature (distinct training values)", fontsize=7.5, color=plotting.TEXT_2, va="top")
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    plotting.save(fig, "q4e_importance")


def main() -> None:
    sel = json.loads((config.RESULTS / "q4_selected.json").read_text())
    q4b = json.loads((config.RESULTS / "q4b_summary.json").read_text())
    grid = pd.read_csv(config.TABLES / "q4a_grid_results.csv")
    q2grid = pd.read_csv(config.TABLES / "q2b_grid_results.csv")
    q2val = pd.read_csv(config.TABLES / "q2c_validation_full.csv")
    X, y = load_partition("train")
    V, yv_s = load_partition("val")
    yv = yv_s.to_numpy()
    raw = list(X.columns)

    # ---- validation scores ------------------------------------------------------------------------
    models, probs, rows = {}, {}, []
    for fam in ORDER:
        m = model_for(fam, sel).fit(X, y)
        models[fam] = m
        p = m.predict_proba(V)[:, 1]
        probs[fam] = p
        if fam == "lr":
            cv = q2grid[(q2grid.family == "lr") & (q2grid.config_id == json.loads(
                (config.RESULTS / "q2_selected.json").read_text())["lr"]["config_id"])].iloc[0]
        else:
            cv = grid[(grid.family == fam) & grid.selected].iloc[0]
        t = sel[fam]["threshold"]
        at_t, at_05 = metrics_at(yv, p, t), metrics_at(yv, p, 0.5)
        rows.append({"family": fam, "threshold": t, "val_macro_f1": at_t["macro_f1"],
                     "val_macro_f1_at_0.5": at_05["macro_f1"], "val_accuracy": at_t["accuracy"],
                     "val_accuracy_at_0.5": at_05["accuracy"], "val_roc_auc": roc_auc_score(yv, p),
                     "val_pr_auc": average_precision_score(yv, p), "val_recall_1": at_t["recall_1"],
                     "val_precision_1": at_t["precision_1"],
                     "cv_macro_f1_mean": cv.fold_macro_f1_mean, "cv_macro_f1_sd": cv.fold_macro_f1_sd,
                     "oof_macro_f1": cv.oof_macro_f1_best_t, "oof_roc_auc": cv.oof_roc_auc})
    # the frozen Q2 model must reproduce its Q2c validation scores
    q2lr = q2val[(q2val.family == "lr") & (q2val.threshold_kind == "tuned")].iloc[0]
    lr_row = next(r for r in rows if r["family"] == "lr")
    assert abs(lr_row["val_macro_f1"] - q2lr.macro_f1) < 1e-12 and abs(lr_row["val_roc_auc"] - q2lr.roc_auc) < 1e-12

    # small interpretable tree (illustration, not a candidate)
    st = q4b["small_tree"]
    small = make_model("tree", st["params"]).fit(X, y)
    ps = small.predict_proba(V)[:, 1]
    a = metrics_at(yv, ps, st["oof_threshold"])
    small_row = {"family": "small_tree", "threshold": st["oof_threshold"], "val_macro_f1": a["macro_f1"],
                 "val_macro_f1_at_0.5": metrics_at(yv, ps, 0.5)["macro_f1"], "val_accuracy": a["accuracy"],
                 "val_accuracy_at_0.5": metrics_at(yv, ps, 0.5)["accuracy"], "val_roc_auc": roc_auc_score(yv, ps),
                 "val_pr_auc": average_precision_score(yv, ps), "val_recall_1": a["recall_1"],
                 "val_precision_1": a["precision_1"], "cv_macro_f1_mean": np.nan, "cv_macro_f1_sd": np.nan,
                 "oof_macro_f1": st["oof_macro_f1"], "oof_roc_auc": st["oof_roc_auc"]}
    res = pd.DataFrame(rows + [small_row])
    pd.DataFrame({"row": np.arange(len(yv)), "y": yv, **probs, "small_tree": ps}).to_csv(
        PRED_DIR / "q4_val.csv", index=False)

    # ---- cost -------------------------------------------------------------------------------------
    cost = {fam: timing(fam, sel, X, y, V) for fam in ORDER}
    for r in rows:
        r.update(cost[r["family"]])
    res = pd.DataFrame(rows + [small_row])
    res.to_csv(config.TABLES / "q4e_validation_full.csv", index=False)

    label = lambda f: "Small tree (Q4b, illustration)" if f == "small_tree" else FAMILY_LABEL[f]
    pm = lambda m, s: "--" if pd.isna(m) else f"{m:.3f} $\\pm$ {s:.3f}"
    tab = pd.DataFrame({
        "Model": [label(f) for f in res.family], "Threshold": [f"{t:.2f}" for t in res.threshold],
        "CV_Macro-F1": [pm(m, s) for m, s in zip(res.cv_macro_f1_mean, res.cv_macro_f1_sd)],
        "Val_Macro-F1": res.val_macro_f1, "Val Macro-F1_at 0.5": res["val_macro_f1_at_0.5"],
        "Val_Accuracy": res.val_accuracy, "Val_ROC-AUC": res.val_roc_auc, "Val_PR-AUC": res.val_pr_auc,
        "Val_recall (death)": res.val_recall_1})
    save_table(tab, "q4e_validation",
               f"Validation comparison ({len(yv):,} patients, scored once). Each model was frozen on the "
               "training folds (Q4a; logistic regression: Q2) and refitted on the whole training partition. "
               "Macro-F1, accuracy and recall at the frozen OOF threshold (Macro-F1 also at 0.5); CV "
               "Macro-F1: mean $\\pm$ SD over the 5 folds at that threshold. The small tree is the Q4b "
               "illustration, not a candidate.", raw_cols=["CV_Macro-F1"], size=r"\scriptsize",
               col_format="lrrrrrrrr", midrule_after=[3, 4])

    n_cores = os.cpu_count()
    ctab = pd.DataFrame({
        "Model": [FAMILY_LABEL[f] for f in ORDER],
        "Configuration": [sel[f].get("description", "frozen Q2 model") for f in ORDER],
        "Fit_s (1 core)": [cost[f]["fit_s"] for f in ORDER],
        "Fit_range s": [f"{cost[f]['fit_s_min']:.3f}--{cost[f]['fit_s_max']:.3f}" for f in ORDER],
        "Predict_ms (1 core)": [1000 * cost[f]["predict_s"] for f in ORDER],
        "Fit_s (all cores)": [cost[f].get("fit_s_parallel", np.nan) for f in ORDER],
        "Predict_ms (all cores)": [1000 * cost[f].get("predict_s_parallel", np.nan) for f in ORDER]})
    save_table(ctab, "q4e_cost",
               f"Wall-clock cost on {platform.machine()} ({n_cores} logical cores), Python "
               f"{platform.python_version()}: fit = preprocessing + model on the {len(y):,} training "
               f"patients, median of {FIT_REPEATS} runs (range in the next column); predict = "
               f"predict\\_proba on the {len(yv):,} validation patients, median of {PREDICT_REPEATS} runs. "
               "Single core (n\\_jobs = 1) for every model; the random forest also with all cores "
               "(n\\_jobs = $-1$; the only model here whose fitting parallelises over members).",
               digits=3, size=r"\scriptsize", col_format=r"l>{\raggedright\arraybackslash}p{4.2cm}rrrrr")

    # ---- MDI ---------------------------------------------------------------------------------------
    mdi_raw, mdi_enc = {}, {}
    for fam in FAMILIES:
        clf, pre = models[fam].named_steps["clf"], models[fam].named_steps["pre"]
        enc = pd.Series(clf.feature_importances_, index=pre.get_feature_names_out())
        mdi_enc[fam] = enc
        mdi_raw[fam] = enc.groupby([raw_feature(c, raw) for c in enc.index]).sum().reindex(raw)
    # unpruned tree (overfit reference)
    crit = sel["tree"]["params"]["criterion"]
    deep_params = {"criterion": crit, "max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0}
    deep = make_model("tree", deep_params).fit(X, y)
    deep_enc = pd.Series(deep.named_steps["clf"].feature_importances_, index=deep.named_steps["pre"].get_feature_names_out())
    mdi_raw["deep_tree"] = deep_enc.groupby([raw_feature(c, raw) for c in deep_enc.index]).sum().reindex(raw)
    pd_deep = deep.predict_proba(V)[:, 1]

    # ---- permutation importance on validation -------------------------------------------------------
    perm = {}
    scorers = {fam: {"macro_f1": macro_f1_scorer(sel[fam]["threshold"]), "roc_auc": "roc_auc"} for fam in ORDER}
    deep_t = 0.5
    for fam in ORDER + ["deep_tree"]:
        m = deep if fam == "deep_tree" else models[fam]
        sc = {"macro_f1": macro_f1_scorer(deep_t), "roc_auc": "roc_auc"} if fam == "deep_tree" else scorers[fam]
        r = permutation_importance(m, V, yv, scoring=sc, n_repeats=N_REPEATS, random_state=config.SEED, n_jobs=-1)
        perm[fam] = {k: pd.DataFrame({"mean": r[k].importances_mean, "sd": r[k].importances_std}, index=raw)
                     for k in sc}

    # correlated pair crea / bun: joint vs single permutations (Macro-F1 at frozen threshold, ROC-AUC)
    pair_rows = []
    auc_scorer = lambda est, Xs, ys: roc_auc_score(ys, est.predict_proba(Xs)[:, 1])
    for fam in ORDER:
        for metric, scorer in [("macro_f1", macro_f1_scorer(sel[fam]["threshold"])), ("roc_auc", auc_scorer)]:
            joint = grouped_perm_drop(models[fam], V, yv, ["crea", "bun"], scorer, config.SEED, N_REPEATS)
            pair_rows.append({"family": fam, "metric": metric, "crea": perm[fam][metric].loc["crea", "mean"],
                              "bun": perm[fam][metric].loc["bun", "mean"], "joint": joint.mean(), "joint_sd": joint.std()})
    pair = pd.DataFrame(pair_rows)

    # noise columns: the selected tree models and the unpruned tree refitted with two pure-noise columns
    Xn, Vn = with_noise(X, config.SEED), with_noise(V, config.SEED + 1)
    noise = {}
    for name, fam, prm in [("rf", "rf", sel["rf"]["params"]), ("deep_tree", "tree", deep_params),
                           ("tree", "tree", sel["tree"]["params"]), ("ada", "ada", sel["ada"]["params"]),
                           ("gb", "gb", sel["gb"]["params"])]:
        m = noise_model(fam, prm, raw).fit(Xn, y)
        imp = pd.Series(m.named_steps["clf"].feature_importances_, index=m.named_steps["pre"].get_feature_names_out())
        r = permutation_importance(m, Vn, yv, scoring="roc_auc", n_repeats=N_REPEATS, random_state=config.SEED,
                                   n_jobs=-1)
        pi = pd.Series(r.importances_mean, index=Vn.columns)
        mdi_r = imp.groupby([c.split("__", 1)[1] if c.startswith("noise__") else raw_feature(c.split("__", 1)[1], raw)
                             for c in imp.index]).sum()
        noise[name] = {"mdi_noise_continuous": float(imp["noise__noise_continuous"]),
                       "noise_continuous_used": bool(imp["noise__noise_continuous"] > 0),
                       "mdi_noise_binary": float(imp["noise__noise_binary"]),
                       "mdi_rank_noise_continuous": int((mdi_r > imp["noise__noise_continuous"]).sum() + 1),
                       "n_features": len(mdi_r),
                       "perm_auc_noise_continuous": float(pi["noise_continuous"]),
                       "perm_auc_noise_binary": float(pi["noise_binary"]),
                       "val_auc_with_noise": float(roc_auc_score(yv, m.predict_proba(Vn)[:, 1]))}

    # ---- tables ----------------------------------------------------------------------------------
    full = pd.DataFrame(index=raw)
    full["n_unique_train"] = X.nunique().reindex(raw)
    full["missing_share_train"] = X.isna().mean().reindex(raw)
    for fam in FAMILIES + ["deep_tree"]:
        full[f"mdi_{fam}"] = mdi_raw[fam]
    for fam in ORDER + ["deep_tree"]:
        for k in ("macro_f1", "roc_auc"):
            full[f"perm_{k}_{fam}"] = perm[fam][k]["mean"]
            full[f"perm_{k}_sd_{fam}"] = perm[fam][k]["sd"]
    full.index.name = "feature"
    full.reset_index().to_csv(config.TABLES / "q4e_importance_full.csv", index=False)

    order = full.mdi_rf.sort_values(ascending=False).index
    mt = pd.DataFrame({"Feature": order, "Distinct_values": full.loc[order, "n_unique_train"].astype(int).to_numpy()})
    for fam, col in [("tree", "Decision_tree"), ("rf", "Random_forest"), ("ada", "AdaBoost"),
                     ("gb", "Gradient_boosting"), ("deep_tree", "Unpruned_tree")]:
        mt[col] = full.loc[order, f"mdi_{fam}"].to_numpy()
    save_table(mt, "q4e_mdi",
               "Impurity-based importance (MDI, training fit; each model's importances sum to 1), summed over "
               "the encoded columns of each raw feature (value + missing indicator; one-hot levels). Sorted "
               "by the random forest. Distinct values: in the training partition. Unpruned tree: max depth "
               "unlimited, min leaf 1, no pruning (overfit reference, not a candidate).",
               digits=3, size=r"\scriptsize", col_format="lrrrrrr")
    top_enc = pd.DataFrame({FAMILY_LABEL[f]: [f"{c.split('__', 1)[1]} ({v:.3f})" for c, v in
                                               mdi_enc[f].sort_values(ascending=False).head(8).items()]
                            for f in FAMILIES})
    top_enc.to_csv(config.TABLES / "q4e_mdi_top_encoded.csv", index=False)

    ptab = pd.DataFrame({"Feature": order})
    for fam in ORDER:
        d = perm[fam]["macro_f1"]
        ptab[FAMILY_LABEL[fam].replace(" (Q2)", "")] = [f"{round(d.loc[c, 'mean'], 3) + 0.0:.3f} $\\pm$ {d.loc[c, 'sd']:.3f}"
                                                       .replace("-", "$-$") for c in order]
    save_table(ptab, "q4e_permutation",
               f"Permutation importance on the validation partition: drop in Macro-F1 (at each model's frozen "
               f"threshold) when one raw column is shuffled, mean $\\pm$ SD over {N_REPEATS} shuffles (seed "
               f"{config.SEED}); the value and its missing indicator move together. Negative = shuffling "
               "helped (noise). Same row order as the MDI table; ROC-AUC drops in q4e\\_importance\\_full.csv.",
               raw_cols=list(ptab.columns[1:]), size=r"\scriptsize", col_format="lrrrrr")

    comp = []
    for fam in FAMILIES + ["deep_tree"]:
        md = full[f"mdi_{fam}"]
        pf, pa = full[f"perm_macro_f1_{fam}"], full[f"perm_roc_auc_{fam}"]
        r_md, r_pa = md.rank(ascending=False, method="min"), pa.rank(ascending=False, method="min")
        gap = (r_pa - r_md)[md > 0].sort_values(ascending=False)
        gap = gap[gap >= 1]
        infl = [f"{f} ({r_md[f]:.0f} $\\rightarrow$ {r_pa[f]:.0f})" for f in gap.index[:3]] or ["none"]
        nz = noise.get(fam)
        comp.append({"Model": "Unpruned tree" if fam == "deep_tree" else FAMILY_LABEL[fam],
                     "Spearman_MDI vs perm F1": f"{spearmanr(md, pf).statistic:.3f}",
                     "Spearman_MDI vs perm AUC": f"{spearmanr(md, pa).statistic:.3f}",
                     "Top-5 MDI": ", ".join(md.sort_values(ascending=False).head(5).index),
                     "Top-5 permutation": ", ".join(pa.sort_values(ascending=False).head(5).index),
                     "Most MDI-inflated_(MDI rank $\\rightarrow$ perm rank)": ", ".join(infl),
                     "Noise column_MDI share (rank of 27)": (f"{nz['mdi_noise_continuous']:.3f} ({nz['mdi_rank_noise_continuous']})"
                                                             if nz["noise_continuous_used"] else "0 (not used)"),
                     "Val_ROC-AUC": f"{roc_auc_score(yv, pd_deep if fam == 'deep_tree' else probs[fam]):.3f}"})
    comp = pd.DataFrame(comp)
    save_table(comp, "q4e_mdi_vs_permutation",
               "MDI (training fit) vs permutation importance (validation) over the 25 raw features: Spearman "
               "rank agreement with the drop in Macro-F1 (frozen threshold) and in ROC-AUC, the five most important features under each, and the three "
               "features whose MDI rank is furthest above their permutation rank (among features with MDI "
               "$>$ 0 and a gap of at least one rank; rank 1 = most important, ties share the best rank; "
               "permutation rank by ROC-AUC drop). Noise column: MDI share and rank of a pure N(0, 1) column "
               "appended in a refit of the same configuration (27 features: 25 raw + continuous and binary "
               "noise); a noise column has no real importance.",
               raw_cols=list(comp.columns), size=r"\scriptsize",
               col_format=r"lrr>{\raggedright\arraybackslash}p{2.6cm}>{\raggedright\arraybackslash}p{2.6cm}"
                          r">{\raggedright\arraybackslash}p{3.2cm}rr")
    tex = config.TABLES / "q4e_mdi_vs_permutation.tex"
    tex.write_text(tex.read_text().replace(r"(MDI rank \$\textbackslash{}rightarrow\$ perm rank)",
                                           r"(MDI rank $\rightarrow$ perm rank)"))

    importance_figure(full)

    summary = {"validation": res.set_index("family").to_dict(orient="index"),
               "cost_machine": {"machine": platform.machine(), "logical_cores": n_cores,
                                "python": platform.python_version()},
               "mdi_top_encoded": {f: mdi_enc[f].sort_values(ascending=False).head(10).to_dict() for f in FAMILIES},
               "adlp_split": {f: {"adlp": float(mdi_enc[f].get("num_ind__adlp", np.nan)),
                                  "missing_adlp": float(mdi_enc[f].get("num_ind__missing_adlp", np.nan))}
                              for f in FAMILIES},
               "crea_bun_pair": pair.to_dict(orient="records"), "noise_columns": noise,
               "deep_tree": {"params": deep_params, "n_leaves": int(deep.named_steps["clf"].get_n_leaves()),
                             "val_roc_auc": roc_auc_score(yv, pd_deep)},
               "mdi_vs_perm": comp.to_dict(orient="records"),
               "permutation": {"n_repeats": N_REPEATS, "seed": config.SEED, "partition": "validation"}}
    save_json(summary, "q4e_summary")
    pd.set_option("display.width", 250)
    print(res.drop(columns=[c for c in res.columns if c.startswith("fit") or c.startswith("predict")]).round(4).to_string(index=False))
    print(ctab.round(3).to_string(index=False))
    print(mt.round(3).to_string(index=False))
    print(top_enc.to_string(index=False))
    print(comp.round(3).to_string(index=False))
    print(pair.round(4).to_string(index=False))
    print(json.dumps(noise, indent=1))


if __name__ == "__main__":
    main()
