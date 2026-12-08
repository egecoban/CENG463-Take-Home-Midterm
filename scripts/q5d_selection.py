"""Q5d -- multi-criteria comparison, the frozen selection rule, and its sensitivity (D-64, D-65).

Criteria (all scaled to [0, 1], higher is better) and base weights:
  performance      0.35  0.5 * minmax(validation Macro-F1) + 0.5 * minmax(validation PR-AUC)
  robustness       0.25  minmax(mean validation Macro-F1 over the Q5b 10-75 % levels)
  interpretability 0.20  rubric (score - 1) / 4
  cost             0.10  mean of the inverse min-max of log10(single-core fit s) and log10(predict s)
  complexity       0.10  rubric (score - 1) / 4
Total = weighted sum; the highest total is selected; a tie goes to the higher performance score.

Sensitivity: six weight profiles; 5,000 weight vectors from Dirichlet(1, ..., 1) (uniform on the
simplex, default_rng(463)); two other normalisations (every criterion min-max, including the
rubrics; average ranks scaled to [0, 1]). A diagnostic that is NOT part of the rule replaces the
robustness input with the mean ROC-AUC over the corrupted levels (Q5b showed that the Macro-F1 drop
at frozen thresholds is mostly a shift of the predicted-positive rate).

Writes results/q5_selection_rule.json (rule, weights, rubrics, scores, winner, input SHA-256) before
any test access. The test partition is not loaded here.

Outputs: results/tables/q5d_criteria.{csv,tex}, q5d_profiles.{csv,tex}, q5d_dirichlet.csv, q5d_one_at_a_time.csv (+ _full.csv raw)
         results/figures/q5d_selection.{pdf,png}; results/q5_selection_rule.json, q5d_summary.json
Run:  python -m scripts.q5d_selection
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src import config, plotting
from src.candidates import CANDIDATES, LABEL, SHORT, frozen
from src.tables import save_json, save_table

CRITERIA = ["performance", "robustness", "interpretability", "cost", "complexity"]
CRIT_LABEL = {"performance": "Performance", "robustness": "Robustness", "interpretability": "Interpretability",
              "cost": "Cost", "complexity": "Simplicity"}
PROFILES = {   # performance, robustness, interpretability, cost, complexity (D-64 baseline, D-65 others)
    "Baseline": [0.35, 0.25, 0.20, 0.10, 0.10],
    "Performance-first": [0.60, 0.15, 0.10, 0.075, 0.075],
    "Interpretability-first": [0.25, 0.15, 0.45, 0.05, 0.10],
    "Robustness-first": [0.25, 0.50, 0.10, 0.075, 0.075],
    "Cost-first": [0.25, 0.15, 0.10, 0.40, 0.10],
    "Equal": [0.20, 0.20, 0.20, 0.20, 0.20],
}
INTERPRETABILITY = {"tree": 5.0, "lr": 4.0, "catnb": 3.5, "rf": 2.0, "gb": 1.5, "ada": 1.5}
COMPLEXITY = {"tree": 5.0, "lr": 4.5, "catnb": 3.5, "rf": 3.5, "ada": 2.5, "gb": 2.5}
RUBRIC_NOTES = {
    "interpretability": {
        "tree": "one tree: every prediction is a readable path of threshold rules (depth 8, so long paths)",
        "lr": "additive in log-odds; one signed coefficient per encoded column (49, standardised)",
        "catnb": "additive per-feature log-likelihood tables, but on bins and under the independence assumption",
        "rf": "100 deep trees; only post-hoc summaries (importance, partial dependence)",
        "gb": "200 sequential trees on residuals; only post-hoc summaries",
        "ada": "750 reweighted trees; only post-hoc summaries; squeezed probabilities (Q4d)"},
    "complexity": {
        "tree": "one standard estimator, no scaling, few hyperparameters",
        "lr": "standard estimator plus scaling and normal-value imputation in the pipeline",
        "catnb": "custom binning / encoding class around CategoricalNB",
        "rf": "standard estimator, 100 trees, larger stored model, seed needed for reproducibility",
        "ada": "sequential ensemble, coupled learning rate and number of rounds",
        "gb": "sequential ensemble, coupled learning rate, rounds and depth"},
}
N_DIRICHLET, SEED = 5_000, 463
INPUTS = ["q2_selected.json", "q4_selected.json", "predictions/q5_val.csv", "tables/q5a_candidates_full.csv",
          "tables/q5a_cost.csv", "q5b_summary.json", "tables/q5b_robustness_full.csv"]


def minmax(x: pd.Series) -> pd.Series:
    return (x - x.min()) / (x.max() - x.min())


def rank01(x: pd.Series) -> pd.Series:
    r = pd.Series(rankdata(x, method="average"), index=x.index)   # 1 = worst
    return (r - 1) / (len(x) - 1)


def raw_inputs() -> pd.DataFrame:
    cand = pd.read_csv(config.TABLES / "q5a_candidates_full.csv").set_index("family").loc[CANDIDATES]
    cost = pd.read_csv(config.TABLES / "q5a_cost.csv").set_index("family").loc[CANDIDATES]
    rob = json.loads((config.RESULTS / "q5b_summary.json").read_text())["per_model"]
    agg = pd.read_csv(config.TABLES / "q5b_robustness_full.csv")
    auc_corr = agg[agg.severity > 0].groupby("family").roc_auc_mean.mean()
    return pd.DataFrame({
        "val_macro_f1": cand.val_macro_f1, "val_pr_auc": cand.val_pr_auc,
        "robust_macro_f1": [rob[f]["mean_corrupted_macro_f1"] for f in CANDIDATES],
        "relative_drop": [rob[f]["relative_drop"] for f in CANDIDATES],
        "robust_roc_auc": auc_corr.loc[CANDIDATES],
        "fit_s": cost.fit_s, "predict_s": cost.predict_s,
        "interpretability_rubric": pd.Series(INTERPRETABILITY), "complexity_rubric": pd.Series(COMPLEXITY),
    }, index=CANDIDATES)


def criteria(raw: pd.DataFrame, norm: str = "rule", robust_col: str = "robust_macro_f1") -> pd.DataFrame:
    """norm: 'rule' (empirical min-max, rubrics absolute), 'minmax' (everything min-max), 'rank'."""
    scale = {"rule": minmax, "minmax": minmax, "rank": rank01}[norm]
    out = pd.DataFrame(index=raw.index)
    out["performance"] = 0.5 * scale(raw.val_macro_f1) + 0.5 * scale(raw.val_pr_auc)
    out["robustness"] = scale(raw[robust_col])
    out["cost"] = 0.5 * scale(-np.log10(raw.fit_s)) + 0.5 * scale(-np.log10(raw.predict_s))
    for c, col in [("interpretability", "interpretability_rubric"), ("complexity", "complexity_rubric")]:
        out[c] = (raw[col] - 1) / 4 if norm == "rule" else scale(raw[col])
    return out[CRITERIA]


def winner(scores: pd.DataFrame, w) -> tuple[str, pd.Series]:
    total = scores.to_numpy() @ np.asarray(w, float)
    t = pd.Series(total, index=scores.index)
    best = t[np.isclose(t, t.max(), rtol=0, atol=1e-12)].index
    return max(best, key=lambda f: scores.loc[f, "performance"]), t


def dirichlet_wins(scores: pd.DataFrame, W: np.ndarray) -> pd.Series:
    T = W @ scores.to_numpy().T                                   # (N, models)
    win = []
    perf = scores.performance.to_numpy()
    for row in T:
        cand = np.flatnonzero(np.isclose(row, row.max(), rtol=0, atol=1e-12))
        win.append(scores.index[cand[np.argmax(perf[cand])]])
    return pd.Series(win)


def sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    raw = raw_inputs()
    sc = criteria(raw)
    base_w = PROFILES["Baseline"]
    sel, total = winner(sc, base_w)

    # ---- criteria table -----------------------------------------------------------------------------
    crit = raw.join(sc.add_prefix("score_"))
    crit["total_baseline"] = total
    crit["rank_baseline"] = total.rank(ascending=False, method="min").astype(int)
    crit.to_csv(config.TABLES / "q5d_criteria_full.csv")
    tab = pd.DataFrame({
        "Model": [SHORT[f] for f in CANDIDATES],
        "Val_Macro-F1": raw.val_macro_f1, "Val_PR-AUC": raw.val_pr_auc,
        "Corrupted_Macro-F1": raw.robust_macro_f1,
        "Rel._drop": [f"{100 * x:.1f}\\%" for x in raw.relative_drop],
        "Fit_s": [f"{x:.3f}" for x in raw.fit_s], "Predict_ms": [f"{1000 * x:.1f}" for x in raw.predict_s],
        "Interp._rubric": raw.interpretability_rubric.map("{:.1f}".format),
        "Simplicity_rubric": raw.complexity_rubric.map("{:.1f}".format),
        **{f"Score_{n}": sc[c] for c, n in zip(CRITERIA, ["Perf.", "Robust.", "Interp.", "Cost", "Simpl."])},
        "Total": total})
    save_table(tab, "q5d_criteria",
               "Q5d criteria. Left: raw inputs (validation; Corrupted Macro-F1 = mean over the Q5b "
               "10--75\\,\\% levels; single-core cost from Q4e / Q5a; rubric scores 1--5). Right: criterion "
               "scores in [0, 1] (higher is better: empirical criteria min-max over the six models, "
               "rubrics (score $-$ 1) / 4) and the weighted total under the baseline weights "
               "0.35 / 0.25 / 0.20 / 0.10 / 0.10.",
               raw_cols=["Rel._drop"], size=r"\scriptsize", col_format="l" + "r" * (len(tab.columns) - 1))

    # ---- weight profiles and normalisations --------------------------------------------------------
    norms = {"rule": sc, "minmax": criteria(raw, "minmax"), "rank": criteria(raw, "rank"),
             "rule, ROC-AUC robustness (diagnostic)": criteria(raw, "rule", "robust_roc_auc")}
    prof_rows = []
    for name, w in PROFILES.items():
        r = {"Profile": name, "Weights": " / ".join(f"{x:g}" for x in w)}
        for nk, s in norms.items():
            wn, t = winner(s, w)
            r[nk] = wn
            if nk == "rule":
                rest = t.drop(wn).sort_values(ascending=False)          # runner-up after the tie rule
                r["total_winner"], r["runner_up"], r["margin"] = t[wn], rest.index[0], t[wn] - rest.iloc[0]
                r["ranking"] = " > ".join(SHORT[f] for f in [wn] + list(rest.index))
        prof_rows.append(r)
    prof = pd.DataFrame(prof_rows)
    prof.to_csv(config.TABLES / "q5d_profiles_full.csv", index=False)

    W = np.random.default_rng(SEED).dirichlet(np.ones(len(CRITERIA)), size=N_DIRICHLET)
    dir_rows, dir_share = [], {}
    for nk, s in norms.items():
        wins = dirichlet_wins(s, W)
        share = wins.value_counts(normalize=True).reindex(CANDIDATES, fill_value=0.0)
        dir_share[nk] = share
        for f in CANDIDATES:
            m = (wins == f).to_numpy()
            dir_rows.append({"normalisation": nk, "family": f, "win_share": share[f],
                             **{f"mean_w_{c}_when_winning": (W[m, i].mean() if m.any() else np.nan)
                                for i, c in enumerate(CRITERIA)}})
    dirichlet = pd.DataFrame(dir_rows)
    dirichlet.to_csv(config.TABLES / "q5d_dirichlet.csv", index=False)
    # One criterion's weight varied from 0 to 1, the other four keep their baseline proportions:
    # the weight intervals in which each model is selected (scanned on a 0.005 grid; the totals are
    # linear in the weight, so each switch point between two adjacent intervals is solved exactly).
    base = np.asarray(base_w)
    flip = []
    for i, c in enumerate(CRITERIA):
        others = np.delete(base, i) / np.delete(base, i).sum()
        grid = np.round(np.arange(0, 1.0001, 0.005), 3)
        wins = [winner(sc, np.insert(others * (1 - wi), i, wi))[0] for wi in grid]
        start = 0
        for j in range(1, len(grid) + 1):
            if j == len(grid) or wins[j] != wins[start]:
                flip.append({"criterion": c, "baseline_weight": base[i], "grid_step": 0.005,
                             "weight_from": grid[start], "weight_to": grid[j - 1], "selected": wins[start]})
                start = j
    for k in range(1, len(flip)):
        if flip[k]["criterion"] != flip[k - 1]["criterion"]:
            continue
        i = CRITERIA.index(flip[k]["criterion"])
        others = np.delete(base, i) / np.delete(base, i).sum()
        e = np.eye(len(CRITERIA))[i]
        d = (sc.loc[flip[k - 1]["selected"]] - sc.loc[flip[k]["selected"]]).to_numpy()
        a0 = d @ np.insert(others, i, 0.0)                     # difference at weight 0 ...
        a1 = d @ e                                             # ... and at weight 1 (linear in between)
        flip[k]["exact_switch_from_previous"] = float(a0 / (a0 - a1))
    flips = pd.DataFrame(flip)
    flips.to_csv(config.TABLES / "q5d_one_at_a_time.csv", index=False)

    ptab = prof[["Profile", "Weights"]].copy()
    ptab["Selected"] = [SHORT[f] for f in prof.rule]
    ptab["Runner-up"] = [SHORT[f] for f in prof.runner_up]
    ptab["Margin"] = prof.margin
    ptab["All min-max"] = [SHORT[f] for f in prof.minmax]
    ptab["Rank"] = [SHORT[f] for f in prof["rank"]]
    ptab["ROC-AUC robustness"] = [SHORT[f] for f in prof["rule, ROC-AUC robustness (diagnostic)"]]
    sh = lambda nk: ", ".join(f"{SHORT[f]} {100 * v:.1f}\\%" for f, v in dir_share[nk].sort_values(ascending=False).items() if v > 0)
    save_table(ptab, "q5d_profiles",
               "Sensitivity of the selection. Weights: performance / robustness / interpretability / cost / "
               "simplicity. Selected, runner-up and margin (difference of weighted totals) under the frozen "
               "normalisation; then the winner when every criterion is min-max scaled, when every criterion "
               "is replaced by its rank, and (diagnostic, not part of the rule) when robustness uses the mean "
               f"ROC-AUC over the corrupted levels. Over {N_DIRICHLET:,} Dirichlet(1) weight vectors the "
               f"frozen normalisation selects {sh('rule')}.",
               size=r"\scriptsize", col_format="llllrlll")

    # ---- figure -------------------------------------------------------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    ccol = dict(zip(CRITERIA, plotting.SERIES[:5]))
    order = total.sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
    ax = axes[0]
    left = np.zeros(len(order))
    for i, c in enumerate(CRITERIA):
        v = (sc.loc[order, c] * base_w[i]).to_numpy()
        ax.barh(range(len(order)), v, left=left, color=ccol[c], height=0.62, edgecolor="white", lw=1.5,
                label=f"{CRIT_LABEL[c]} ({base_w[i]:g})")
        left += v
    for y_, f in enumerate(order):
        ax.text(left[y_] + 0.01, y_, f"{total[f]:.3f}", va="center", fontsize=8, color=plotting.TEXT)
    ax.set_yticks(range(len(order)), [SHORT[f] for f in order])
    ax.set_xlim(0, 1)
    ax.set_xlabel("weighted total (baseline weights)")
    ax.set_title("(a) contribution of each criterion", fontsize=9)
    ax.legend(loc="lower right", fontsize=7, frameon=True, framealpha=0.95)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    nks = ["rule", "minmax", "rank"]
    nk_lab = {"rule": "frozen rule", "minmax": "all min-max", "rank": "rank"}
    shades = ["#0e3d7e", "#257de0", "#84b9f3"]
    yy = np.arange(len(CANDIDATES))
    for j, nk in enumerate(nks):
        ax.barh(yy + (j - 1) * 0.26, dir_share[nk].loc[CANDIDATES].to_numpy(), height=0.24, color=shades[j],
                label=nk_lab[nk])
    ax.set_yticks(yy, [SHORT[f] for f in CANDIDATES])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"share of {N_DIRICHLET:,} Dirichlet(1) weight vectors won")
    ax.set_title("(b) winner under random weights", fontsize=9)
    ax.legend(loc="lower right", fontsize=7)
    ax.grid(axis="y", visible=False)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16, top=0.9)
    plotting.save(fig, "q5d_selection")

    # ---- frozen rule --------------------------------------------------------------------------------
    fr = frozen()
    rule = {
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "test_partition_opened": False,
        "selected": sel, "selected_label": LABEL[sel],
        "selected_params": fr[sel]["params"], "selected_threshold": fr[sel]["threshold"],
        "rule": ("weighted sum of five criteria scaled to [0, 1]; highest total selected; ties -> higher "
                 "performance criterion"),
        "weights": dict(zip(CRITERIA, base_w)),
        "criterion_definitions": {
            "performance": "0.5*minmax(val Macro-F1 at frozen threshold) + 0.5*minmax(val PR-AUC)",
            "robustness": "minmax(mean val Macro-F1 over Q5b MCAR levels 10/25/50/75 %)",
            "interpretability": "(rubric - 1) / 4", "cost": "0.5*(1-minmax(log10 fit_s)) + 0.5*(1-minmax(log10 predict_s)), single core",
            "complexity": "(rubric - 1) / 4 (higher = simpler)"},
        "rubrics": {"interpretability": INTERPRETABILITY, "complexity": COMPLEXITY, "notes": RUBRIC_NOTES},
        "raw_inputs": raw.to_dict(orient="index"), "scores": sc.to_dict(orient="index"),
        "totals_baseline": total.to_dict(), "ranking_baseline": list(total.sort_values(ascending=False).index),
        "profiles": prof.set_index("Profile")[["Weights", "rule", "runner_up", "margin", "minmax", "rank"]].to_dict(orient="index"),
        "dirichlet_win_share": {nk: s.to_dict() for nk, s in dir_share.items()},
        "one_at_a_time_weight_intervals": flips.to_dict(orient="records"),
        "candidates_frozen": {f: {"params": fr[f]["params"], "threshold": fr[f]["threshold"]} for f in CANDIDATES},
        "q5e_plan": ("evaluate all six frozen candidates once on the locked test partition: train-only fits "
                     "(D-20, no refit), frozen thresholds; report Macro-F1, ROC-AUC, PR-AUC and the "
                     "confusion matrix for each, the selected model named in advance"),
        "input_sha256": {p: sha(config.RESULTS / p) for p in INPUTS},
    }
    save_json(rule, "q5_selection_rule")
    save_json({"selected": sel, "totals": total.to_dict(), "profiles": prof.to_dict(orient="records"),
               "dirichlet": {nk: s.to_dict() for nk, s in dir_share.items()},
               "one_at_a_time_weight_intervals": flips.to_dict(orient="records")}, "q5d_summary")

    pd.set_option("display.width", 250)
    print(crit.round(4).T.to_string())
    print(prof.drop(columns=["Weights"]).round(4).to_string(index=False))
    print(pd.DataFrame(dir_share).round(3).to_string())
    print(flips.to_string(index=False))
    print("SELECTED:", sel)


if __name__ == "__main__":
    main()
