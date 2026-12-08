"""Q4b -- single decision tree: split criterion, complexity controls, a small interpretable tree.

Reads the Q4a grid (no new tuning). Reports
  * the best configuration per criterion (each with its own ccp_alpha) and a paired comparison of
    Gini vs entropy at identical (max_depth, min_samples_leaf, ccp_alpha);
    ccp_alpha is measured in units of the criterion's impurity (entropy in bits is about twice the
    Gini impurity near the base rate), so pairs with ccp_alpha > 0 do not prune equally; the
    unpruned pairs (ccp_alpha = 0) are the clean comparison. criterion = "log_loss" is the same
    impurity as "entropy" in scikit-learn (verified bit-identical), so it is not a separate level.
  * complexity curves (max_depth, min_samples_leaf, ccp_alpha) with training-fold vs held-out scores;
  * a small tree for interpretation: the selected tree if its depth <= 4, otherwise max_depth = 3,
    min_samples_leaf = 40 (selected criterion, no pruning), fitted on the training partition;
    its CV score (same folds and protocol) is reported, and every root-to-leaf path is listed with
    the training patients and in-hospital deaths in the leaf.

Outputs: results/tables/q4b_criterion.{csv,tex}, q4b_criterion_paired.{csv,tex}, q4b_tree_paths.{csv,tex}
         results/figures/q4b_tree_complexity.{pdf,png}, q4b_small_tree.{pdf,png}; results/q4b_summary.json
Run:  python -m scripts.q4b_tree
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.q4a_tune import refit_oof
from src import config, plotting
from src.classifiers import best_threshold
from src.support2 import cv_splits, load_partition
from src.tables import save_json, save_table
from src.trees import BASE_GRIDS, make_model

SMALL = {"max_depth": 3, "min_samples_leaf": 40, "ccp_alpha": 0.0}


def load_tree_grid() -> pd.DataFrame:
    g = pd.read_csv(config.TABLES / "q4a_grid_results.csv")
    g = g[g.family == "tree"].copy()
    bases = BASE_GRIDS["tree"]
    for k in ("criterion", "max_depth", "min_samples_leaf", "ccp_alpha"):
        g[k] = [bases[int(b)][k] for b in g.base_id]
    g["depth_key"] = g.max_depth.map(lambda d: 99 if pd.isna(d) else d)
    return g


def criterion_tables(g: pd.DataFrame) -> dict:
    rows = []
    for crit, h in g.groupby("criterion"):
        b = h.sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0]
        u = h[h.ccp_alpha == 0].sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0]
        for kind, r in [("best overall", b), ("best unpruned (ccp alpha 0)", u)]:
            rows.append({"Criterion": crit, "Row": kind,
                         "Max depth": "unlimited" if pd.isna(r.max_depth) else str(int(r.max_depth)),
                         "Min leaf": int(r.min_samples_leaf), "ccp alpha": f"{r.ccp_alpha:g}",
                         "Leaves": r.n_leaves_mean, "OOF_Macro-F1": r.oof_macro_f1_best_t,
                         "Fold_Macro-F1": f"{r.fold_macro_f1_mean:.3f} $\\pm$ {r.fold_macro_f1_sd:.3f}",
                         "OOF_ROC-AUC": r.oof_roc_auc, "OOF_PR-AUC": r.oof_pr_auc,
                         "Train-fold_ROC-AUC": r.train_roc_auc_mean})
    best = pd.DataFrame(rows)
    best["Leaves"] = best.Leaves.map(lambda v: f"{v:.1f}")
    save_table(best, "q4b_criterion",
               "Decision tree: best configuration per split criterion (training OOF, Q4a grid of "
               f"{len(g) // 2:,} configurations per criterion). Leaves: mean number of leaves of the 5 fold "
               "trees. Fold Macro-F1: mean $\\pm$ SD over folds at the configuration's OOF threshold.",
               raw_cols=["Fold_Macro-F1"], size=r"\scriptsize", col_format="llrrrrrrrrr", midrule_after=[1])

    key = ["depth_key", "min_samples_leaf", "ccp_alpha"]       # depth_key: unlimited -> 99
    gi = g[g.criterion == "gini"].set_index(key)
    en = g[g.criterion == "entropy"].set_index(key)
    pair = gi[["oof_macro_f1_best_t", "oof_roc_auc", "n_leaves_mean"]].join(
        en[["oof_macro_f1_best_t", "oof_roc_auc", "n_leaves_mean"]], suffixes=("_gini", "_entropy"))
    pair = pair.reset_index()
    pair["d_f1"] = pair.oof_macro_f1_best_t_entropy - pair.oof_macro_f1_best_t_gini
    pair["d_auc"] = pair.oof_roc_auc_entropy - pair.oof_roc_auc_gini
    pair.to_csv(config.TABLES / "q4b_criterion_pairs_full.csv", index=False)

    def summ(h, label):
        return {"Pairs": label, "n": len(h),
                "Mean_diff Macro-F1": h.d_f1.mean(), "Median_diff Macro-F1": h.d_f1.median(),
                "Entropy_better": int((h.d_f1 > 0).sum()), "Gini_better": int((h.d_f1 < 0).sum()),
                "Equal": int((h.d_f1 == 0).sum()), "Mean_diff ROC-AUC": h.d_auc.mean(),
                "Largest_|diff| Macro-F1": h.d_f1.abs().max()}
    shallow = pair.depth_key <= 4
    ps = pd.DataFrame([summ(pair[pair.ccp_alpha == 0], "unpruned (ccp alpha 0)"),
                       summ(pair[(pair.ccp_alpha == 0) & shallow], "unpruned, max depth $\\leq$ 4"),
                       summ(pair[(pair.ccp_alpha == 0) & ~shallow], "unpruned, max depth $>$ 4"),
                       summ(pair, "all (incl. ccp alpha $>$ 0)")])
    save_table(ps, "q4b_criterion_paired",
               "Paired Gini vs entropy comparison at identical (max depth, min leaf, ccp alpha): "
               "difference = entropy $-$ Gini in OOF Macro-F1 (each at its own threshold) and OOF "
               "ROC-AUC. ccp alpha is in impurity units of the criterion (entropy in bits is about "
               "twice the Gini impurity at a 26\\% base rate), so the pruned pairs do not prune equally; "
               "the unpruned pairs are the clean comparison.", raw_cols=["Pairs"], digits=4,
               size=r"\scriptsize", col_format=r">{\raggedright\arraybackslash}p{4.4cm}rrrrrrrr")
    return {"pairs": ps.to_dict(orient="records"), "best": best.to_dict(orient="records")}


def complexity_figure(g: pd.DataFrame, sel: dict) -> None:
    """Each control varied alone, starting from the fully grown tree (the other two at their least
    restrictive value: max_depth unlimited, min_samples_leaf 1, ccp_alpha 0); the selected tree's
    held-out ROC-AUC as a reference line."""
    import matplotlib.pyplot as plt
    plotting.setup()
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.1))
    free = {"max_depth": None, "min_samples_leaf": 1, "ccp_alpha": 0.0}
    sel_row = g[g.selected].iloc[0]
    specs = [("max_depth", "max_depth (unlimited at the right)"), ("min_samples_leaf", "min_samples_leaf"),
             ("ccp_alpha", "ccp_alpha (impurity units)")]
    for ax, (ctl, xlabel) in zip(axes, specs):
        for i, crit in enumerate(["gini", "entropy"]):
            h = g[g.criterion == crit]
            for k, v in free.items():
                if k != ctl:
                    h = h[h[k].isna()] if v is None else h[h[k] == v]
            xcol = "depth_key" if ctl == "max_depth" else ctl
            h = h.sort_values(xcol)
            x = np.arange(len(h)) if ctl == "max_depth" else h[xcol].to_numpy()
            if ctl == "ccp_alpha":
                x = np.where(x == 0, 1e-4, x)
            col = plotting.SERIES[i]
            ax.plot(x, h.oof_roc_auc, color=col, marker="o", ms=3.5, label=f"{crit}: held-out (OOF)")
            ax.plot(x, h.train_roc_auc_mean, color=col, ls="--", lw=1.4, label=f"{crit}: training folds")
            if ctl == "max_depth":
                ax.set_xticks(np.arange(len(h)), ["unl." if d is None or pd.isna(d) else str(int(d))
                                                  for d in h.max_depth])
        if ctl == "ccp_alpha":
            ax.set_xscale("log")
            ax.set_xticks([1e-4, 1e-3, 1e-2], ["0", "0.001", "0.01"])
        if ctl == "min_samples_leaf":
            ax.set_xscale("log")
            ax.set_xticks([1, 5, 10, 20, 40, 80], ["1", "5", "10", "20", "40", "80"])
            ax.minorticks_off()
        ax.axhline(sel_row.oof_roc_auc, color=plotting.TEXT_2, lw=0.8, ls=":")
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.5, 1.005)
    axes[0].set_ylabel("ROC-AUC")
    axes[0].legend(loc="lower left", fontsize=7)
    axes[0].set_title("(a) depth")
    axes[1].set_title("(b) minimum leaf size")
    axes[2].set_title("(c) cost-complexity pruning")
    fig.text(0.5, -0.02, "each control varied alone from the fully grown tree (max_depth unlimited, "
             "min_samples_leaf 1, ccp_alpha 0); dotted line = held-out ROC-AUC of the selected tree "
             f"({sel_row.criterion}, depth {'unlimited' if pd.isna(sel_row.max_depth) else int(sel_row.max_depth)}, leaf {int(sel_row.min_samples_leaf)}, "
             f"alpha {sel_row.ccp_alpha:g})", ha="center", fontsize=8, color=plotting.TEXT_2)
    fig.tight_layout()
    plotting.save(fig, "q4b_tree_complexity")


def describe_split(name: str, thr: float, left: bool) -> str:
    """Readable condition for an encoded column (left branch = value <= threshold)."""
    col = name.split("__", 1)[1]
    if col.startswith("missing_"):
        return f"{col[8:]} {'recorded' if left else 'missing'}"
    for cat in ("sex", "race", "ca", "dzgroup"):
        if col.startswith(cat + "_"):
            return f"{cat} {'$\\neq$' if left else '='} {col[len(cat) + 1:]}"
    if name.startswith("bin__"):
        return f"{col} = {0 if left else 1}"
    return f"{col} {'$\\leq$' if left else '$>$'} {thr:.4g}"


def small_tree(sel_tree: dict, X, y, folds) -> dict:
    """Fit the small interpretable tree on the training partition; paths + figure."""
    import matplotlib.pyplot as plt
    use_selected = sel_tree["params"]["max_depth"] is not None and sel_tree["params"]["max_depth"] <= 4
    params = dict(sel_tree["params"]) if use_selected else {"criterion": sel_tree["params"]["criterion"], **SMALL}
    p_oof = refit_oof("tree", params, X, y, folds)
    t, f1 = best_threshold(y.to_numpy(), p_oof)
    model = make_model("tree", params).fit(X, y)
    clf, names = model.named_steps["clf"], model.named_steps["pre"].get_feature_names_out()
    tr = clf.tree_
    leaf_of = clf.apply(model.named_steps["pre"].transform(X))
    yv = y.to_numpy()

    paths = []

    def walk(node, conds):
        if tr.children_left[node] == -1:
            m = leaf_of == node
            paths.append({"node": node, "conds": conds, "n": int(m.sum()), "deaths": int(yv[m].sum())})
            return
        f, th = tr.feature[node], tr.threshold[node]
        walk(tr.children_left[node], conds + [describe_split(names[f], th, True)])
        walk(tr.children_right[node], conds + [describe_split(names[f], th, False)])
    walk(0, [])
    df = pd.DataFrame(paths)
    df["rate"] = df.deaths / df.n
    df["pred"] = np.where(df.rate >= t, "death", "survival")
    df = df.sort_values("rate", ascending=False).reset_index(drop=True)
    tab = pd.DataFrame({"Leaf": [f"L{i + 1}" for i in range(len(df))],
                        "Path from the root": [" $\\wedge$ ".join(c) for c in df.conds],
                        "Patients": df.n, "Deaths": df.deaths,
                        "Death rate": [f"{r:.1%}".replace("%", "\\%") for r in df.rate],
                        "Prediction": df.pred})
    save_table(tab, "q4b_tree_paths",
               f"Every root-to-leaf path of the small interpretable tree ({params['criterion']}, max depth "
               f"{params['max_depth']}, min leaf {params['min_samples_leaf']}), fitted on the {len(y):,} "
               f"training patients (base rate {yv.mean():.1%}); ".replace("%", "\\%") +
               f"counts are training patients in the leaf. Prediction at the tree's OOF threshold "
               f"{t:.2f}. Missing lab values are imputed with the training median before the split "
               f"(the missing indicator is a separate column). CV of this tree (same folds): OOF "
               f"Macro-F1 {f1:.3f}, ROC-AUC {roc_auc_score(yv, p_oof):.3f}.",
               raw_cols=["Path from the root", "Death rate"], size=r"\scriptsize",
               col_format=r"l>{\raggedright\arraybackslash}p{9.2cm}rrrl")

    # figure: own layout (leaves evenly spaced in left-to-right order, parents centred above)
    plotting.setup()
    dp = clf.decision_path(model.named_steps["pre"].transform(X))   # (patients x nodes) indicator
    node_n = np.asarray(dp.sum(axis=0)).ravel()
    node_d = np.asarray(dp.T @ yv).ravel()
    leaf_label = {int(r.node): f"L{i + 1}" for i, r in df.iterrows()}
    pos, depth_of, counter = {}, {}, [0]

    def place(node, d):
        depth_of[node] = d
        if tr.children_left[node] == -1:
            pos[node] = counter[0]; counter[0] += 1
            return pos[node]
        xl, xr = place(tr.children_left[node], d + 1), place(tr.children_right[node], d + 1)
        pos[node] = (xl + xr) / 2
        return pos[node]
    place(0, 0)
    ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd"]
    max_d = max(depth_of.values())
    fig, ax = plt.subplots(figsize=(12.5, 1.25 * (max_d + 1) + 0.4))
    for node in range(tr.node_count):
        x, yy = pos[node], -depth_of[node]
        if tr.children_left[node] != -1:
            for child, lab in [(tr.children_left[node], "yes"), (tr.children_right[node], "no")]:
                cx, cy = pos[child], -depth_of[child]
                ax.plot([x, cx], [yy, cy], color=plotting.TEXT_2, lw=0.9, zorder=1)
                ax.text((x + cx) / 2, (yy + cy) / 2, lab, fontsize=7, color=plotting.TEXT_2, ha="center",
                        va="center", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=2)
        rate = node_d[node] / node_n[node]
        if tr.children_left[node] == -1:
            head = f"{leaf_label[node]}: {'death' if rate >= t else 'survival'}"
        else:
            cond = describe_split(names[tr.feature[node]], tr.threshold[node], True)
            head = cond.replace("$\\leq$", "<=").replace("$\\neq$", "!=") + " ?"
        ax.text(x, yy, f"{head}\nn = {int(node_n[node]):,}, {rate:.0%} died", ha="center", va="center",
                fontsize=7.5, color=plotting.TEXT if rate < 0.45 else "white", zorder=3,
                bbox=dict(boxstyle="round,pad=0.4", fc=ramp[min(int(rate / 0.6 * len(ramp)), len(ramp) - 1)],
                          ec=plotting.TEXT_2, lw=0.8))
    ax.set_xlim(-0.6, counter[0] - 0.4)
    ax.set_ylim(-max_d - 0.45, 0.45)
    ax.axis("off")
    ax.set_title("yes / no = answer to the node's question; box shade = in-hospital death rate in the node "
                 f"(training patients); leaf prediction at the OOF threshold {t:.2f}", fontsize=8, color=plotting.TEXT_2)
    plotting.save(fig, "q4b_small_tree")
    return {"params": params, "used_selected_tree": use_selected, "oof_threshold": t, "oof_macro_f1": f1,
            "oof_roc_auc": roc_auc_score(yv, p_oof), "oof_pr_auc": average_precision_score(yv, p_oof),
            "n_leaves": int(clf.get_n_leaves()),
            "paths": [{"leaf": f"L{i + 1}", "conditions": r.conds, "n": r.n, "deaths": r.deaths,
                       "death_rate": r.rate} for i, r in df.iterrows()]}


def main() -> None:
    X, y = load_partition("train")
    folds = cv_splits()
    sel = json.loads((config.RESULTS / "q4_selected.json").read_text())
    g = load_tree_grid()
    crit = criterion_tables(g)
    complexity_figure(g, sel["tree"])
    st = small_tree(sel["tree"], X, y, folds)
    alpha_best = {c: float(h.sort_values(["oof_macro_f1_best_t", "oof_pr_auc"], ascending=False).iloc[0].ccp_alpha)
                  for c, h in g.groupby("criterion")}
    save_json({"selected_tree": sel["tree"], "criterion": crit, "best_ccp_alpha_by_criterion": alpha_best,
               "small_tree": st}, "q4b_summary")
    print(pd.DataFrame(crit["best"]).to_string(index=False))
    print(pd.DataFrame(crit["pairs"]).round(4).to_string(index=False))
    print(json.dumps({k: v for k, v in st.items() if k != "paths"}, indent=1, default=str))
    for p in st["paths"]:
        print(p["leaf"], p["n"], p["deaths"], round(p["death_rate"], 3), " & ".join(p["conditions"]))


if __name__ == "__main__":
    main()
