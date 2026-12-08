"""Q5b -- controlled robustness study on the validation set (D-64, D-65).

Scenario: day-3 physiology is increasingly under-reported (labs not drawn, vitals not charted),
completely at random. In each corrupted copy every observed value of the 15 day-3 physiological
columns (9 labs, 3 vitals, temp, sod, scoma) is masked independently with probability equal to the
severity; demographics, admission columns and adlp are untouched. Severities 0 / 10 / 25 / 50 / 75 %,
R = 20 copies per non-zero severity, masks from default_rng([463, severity index, copy]). All six
frozen candidates (fitted once on train) score the same copies at their frozen thresholds, so the
models are compared on identical perturbations.

Missing values go through each model's own frozen preprocessing: labs get a missing indicator
(trees, LR) or their own "missing" code (CatNB); vitals, temp, sod and scoma are median-filled
(no indicator; in train temp and sod are missing once each, scoma never). An MCAR mask on a lab therefore
looks to the model like a real "not measured", which in training carried information.

Optional diagnostic (not scored, not used in Q5d): +25 % MCAR on adlp on top of the 25 % level,
with its own seeds default_rng([463, 1000, copy]).

Outputs: results/tables/q5b_robustness.{csv,tex}, q5b_robustness_full.csv, q5b_robustness_long.csv, q5b_adlp_diagnostic.csv
         results/figures/q5b_robustness.{pdf,png}; results/q5b_summary.json
Run:  python -m scripts.q5b_robustness
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.q2c_evaluate import metrics_at
from src import config, plotting
from src.candidates import CANDIDATES, LABEL, SHORT, frozen, make_candidate
from src.support2 import LABS, VITALS, load_partition
from src.tables import save_json, save_table

SCENARIO_COLS = LABS + VITALS + ["temp", "sod", "scoma"]
SEVERITIES = [0.0, 0.10, 0.25, 0.50, 0.75]
R = 20
SEED = 463
ADLP_EXTRA, ADLP_SEED_KEY = 0.25, 1000
PRED_DIR = config.RESULTS / "predictions"


def mask_copy(V: pd.DataFrame, s_idx: int, rate: float, r: int) -> pd.DataFrame:
    out = V.copy()
    if rate == 0:
        return out
    rng = np.random.default_rng([SEED, s_idx, r])
    m = rng.random((len(V), len(SCENARIO_COLS))) < rate
    block = out[SCENARIO_COLS].astype(float).to_numpy(copy=True)
    block[m] = np.nan
    out[SCENARIO_COLS] = block
    return out


def scores(y, p, t) -> dict:
    m = metrics_at(y, p, t)
    return {"macro_f1": m["macro_f1"], "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "pred_positive_rate": float((p >= t).mean()), "recall_1": m["recall_1"]}


def main() -> None:
    fr = frozen()
    X, y = load_partition("train")
    V, yv_s = load_partition("val")
    yv = yv_s.to_numpy()
    models = {f: make_candidate(f, fr[f]["params"]).fit(X, y) for f in CANDIDATES}
    saved = pd.read_csv(PRED_DIR / "q5_val.csv")
    for f in CANDIDATES:                                   # the clean level is the Q5a validation result
        assert np.max(np.abs(models[f].predict_proba(V)[:, 1] - saved[f].to_numpy())) < 1e-12

    observed = V[SCENARIO_COLS].notna().to_numpy()
    rows, mask_stats = [], []
    for s_idx, rate in enumerate(SEVERITIES):
        for r in range(1 if rate == 0 else R):
            C = mask_copy(V, s_idx, rate, r)
            now_obs = C[SCENARIO_COLS].notna().to_numpy()
            mask_stats.append({"severity": rate, "copy": r,
                               "share_of_observed_masked": 1 - now_obs.sum() / observed.sum()})
            for f in CANDIDATES:
                p = models[f].predict_proba(C)[:, 1]
                rows.append({"severity": rate, "copy": r, "family": f, **scores(yv, p, fr[f]["threshold"])})
    long = pd.DataFrame(rows)
    long.to_csv(config.TABLES / "q5b_robustness_long.csv", index=False)
    ms = pd.DataFrame(mask_stats).groupby("severity").share_of_observed_masked.agg(["mean", "min", "max"])

    agg = (long.groupby(["family", "severity"])
           .agg(macro_f1_mean=("macro_f1", "mean"), macro_f1_sd=("macro_f1", "std"),
                roc_auc_mean=("roc_auc", "mean"), roc_auc_sd=("roc_auc", "std"),
                pr_auc_mean=("pr_auc", "mean"), pred_positive_rate=("pred_positive_rate", "mean"),
                pred_positive_rate_sd=("pred_positive_rate", "std"),
                recall_1=("recall_1", "mean"))
           .reset_index().fillna({"macro_f1_sd": 0.0, "roc_auc_sd": 0.0, "pred_positive_rate_sd": 0.0}))
    agg.to_csv(config.TABLES / "q5b_robustness_full.csv", index=False)

    # Q5d robustness inputs: mean Macro-F1 over the four corrupted levels and the relative drop
    summ = {}
    for f in CANDIDATES:
        a = agg[agg.family == f].set_index("severity")
        clean = a.loc[0.0, "macro_f1_mean"]
        corr = a.loc[SEVERITIES[1:], "macro_f1_mean"].mean()
        summ[f] = {"clean_macro_f1": float(clean), "mean_corrupted_macro_f1": float(corr),
                   "relative_drop": float((clean - corr) / clean),
                   "macro_f1_at_75": float(a.loc[0.75, "macro_f1_mean"]),
                   "roc_auc_clean": float(a.loc[0.0, "roc_auc_mean"]),
                   "roc_auc_at_75": float(a.loc[0.75, "roc_auc_mean"]),
                   "pred_positive_rate_clean": float(a.loc[0.0, "pred_positive_rate"]),
                   "pred_positive_rate_at_75": float(a.loc[0.75, "pred_positive_rate"])}
    # Paired view: at each corrupted copy, which model has the highest Macro-F1?
    wins = (long[long.severity > 0].pivot_table(index=["severity", "copy"], columns="family", values="macro_f1")
            [CANDIDATES].idxmax(axis=1).groupby(level=0).value_counts().unstack(fill_value=0))

    # ---- LaTeX table: Macro-F1 mean (SD), ROC-AUC and predicted-positive rate per level ---------------
    cell = lambda m, s: f"{m:.3f} ({s:.3f})"
    tab_rows = []
    for f in CANDIDATES:
        a = agg[agg.family == f].set_index("severity")
        row = {"Model": SHORT[f]}
        for sv in SEVERITIES:
            row[f"F1_{int(sv * 100)}%"] = (f"{a.loc[sv, 'macro_f1_mean']:.3f}" if sv == 0
                                          else cell(a.loc[sv, "macro_f1_mean"], a.loc[sv, "macro_f1_sd"]))
        row["AUC_0%"] = a.loc[0.0, "roc_auc_mean"]
        row["AUC_75%"] = a.loc[0.75, "roc_auc_mean"]
        row["Pos. rate_0%"] = a.loc[0.0, "pred_positive_rate"]
        row["Pos. rate_75%"] = a.loc[0.75, "pred_positive_rate"]
        row["Mean F1_10--75%"] = summ[f]["mean_corrupted_macro_f1"]
        row["Rel. drop"] = f"{100 * summ[f]['relative_drop']:.1f}\\%"
        tab_rows.append(row)
    tab = pd.DataFrame(tab_rows)
    save_table(tab, "q5b_robustness",
               "Robustness to MCAR under-reporting of the 15 day-3 physiological columns (validation, "
               f"n = {len(yv):,}). Macro-F1 at the frozen threshold, mean (SD) over {R} masked copies per "
               "level; the same copies for every model; 0\\,\\% is the clean set. AUC = ROC-AUC (mean); "
               "Pos. rate = share predicted `death'. Rel. drop = (clean $-$ mean of the 10--75\\,\\% levels) "
               "/ clean, the Q5d robustness inputs.",
               raw_cols=[c for c in tab.columns if c.startswith("F1_")] + ["Rel. drop"],
               size=r"\scriptsize", col_format="l" + "r" * (len(tab.columns) - 1))

    # ---- optional adlp diagnostic --------------------------------------------------------------------
    diag = []
    for r in range(R):
        C = mask_copy(V, SEVERITIES.index(0.25), 0.25, r)
        rng = np.random.default_rng([SEED, ADLP_SEED_KEY, r])
        a = C["adlp"].astype(float).to_numpy(copy=True)
        a[rng.random(len(a)) < ADLP_EXTRA] = np.nan
        C["adlp"] = a
        for f in CANDIDATES:
            p = models[f].predict_proba(C)[:, 1]
            diag.append({"copy": r, "family": f, **scores(yv, p, fr[f]["threshold"])})
    diag = pd.DataFrame(diag)
    base25 = long.loc[long.severity == 0.25, ["family", "copy", "macro_f1", "roc_auc"]]
    diag = diag.merge(base25, on=["family", "copy"], suffixes=("", "_25"), validate="one_to_one")
    diag["delta_macro_f1_vs_25"] = diag.macro_f1 - diag.macro_f1_25
    diag["delta_roc_auc_vs_25"] = diag.roc_auc - diag.roc_auc_25
    dsum = diag.groupby("family")[["macro_f1", "roc_auc", "pred_positive_rate", "delta_macro_f1_vs_25",
                                   "delta_roc_auc_vs_25"]].mean().loc[CANDIDATES]
    dsum.to_csv(config.TABLES / "q5b_adlp_diagnostic.csv")

    # ---- figure ---------------------------------------------------------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    colors = dict(zip(CANDIDATES, [plotting.SERIES[i] for i in (0, 1, 2, 3, 4, 6)]))
    markers = dict(zip(CANDIDATES, ["o", "s", "^", "D", "v", "P"]))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9), gridspec_kw={"wspace": 0.5})
    xs = np.array(SEVERITIES) * 100
    panels = [("macro_f1_mean", "macro_f1_sd"), ("roc_auc_mean", "roc_auc_sd"),
              ("pred_positive_rate", "pred_positive_rate_sd")]
    for ax, (mcol, scol) in zip(axes, panels):
        ends = []
        for f in CANDIDATES:
            a = agg[agg.family == f].set_index("severity").loc[SEVERITIES]
            m, s = a[mcol].to_numpy(), a[scol].to_numpy()
            ax.fill_between(xs, m - s, m + s, color=colors[f], alpha=0.12, lw=0)
            ax.plot(xs, m, color=colors[f], lw=2, marker=markers[f], ms=6, mec="white", mew=1, label=SHORT[f])
            ends.append((m[-1], f))
        # direct labels at the right end, nudged apart
        ends.sort()
        ypos = [e[0] for e in ends]
        span = ax.get_ylim()[1] - ax.get_ylim()[0]
        gap = 0.055 * span
        for i in range(1, len(ypos)):
            ypos[i] = max(ypos[i], ypos[i - 1] + gap)
        for (yv_end, f), yl in zip(ends, ypos):
            ax.annotate(SHORT[f], (xs[-1], yv_end), xytext=(xs[-1] + 4, yl), textcoords="data", fontsize=7.5,
                        color=plotting.TEXT, va="center",
                        arrowprops=dict(arrowstyle="-", color=plotting.TEXT_2, lw=0.5))
        ax.set_xlim(-3, 92)
        ax.set_xticks(xs)
        ax.set_xlabel("observed day-3 physiology values masked (%)")
    axes[0].set_ylabel("Macro-F1 (frozen threshold)")
    axes[1].set_ylabel("ROC-AUC (threshold-free)")
    axes[2].set_ylabel("share predicted as death (frozen threshold)")
    axes[2].axhline(yv.mean(), color=plotting.TEXT_2, lw=0.8, ls=":")
    axes[0].set_title("(a) Macro-F1 (mean $\\pm$ SD, 20 copies)", fontsize=9)
    axes[1].set_title("(b) ranking: ROC-AUC", fontsize=9)
    axes[2].set_title(f"(c) predicted-positive rate (dotted: death rate {yv.mean():.3f})", fontsize=9)
    axes[0].legend(loc="lower left", fontsize=7, ncol=2)
    fig.subplots_adjust(left=0.06, right=0.975, bottom=0.16, top=0.9)
    plotting.save(fig, "q5b_robustness")

    save_json({"scenario_columns": SCENARIO_COLS, "severities": SEVERITIES, "copies_per_level": R,
               "seed_rule": "default_rng([463, severity_index, copy]); adlp diagnostic default_rng([463, 1000, copy])",
               "observed_cells_in_scenario_columns": int(observed.sum()),
               "realised_share_masked": ms.round(4).to_dict(orient="index"),
               "per_model": summ, "best_model_count_per_level": wins.to_dict(orient="index"),
               "adlp_diagnostic_25_plus_25": dsum.round(5).to_dict(orient="index")}, "q5b_summary")
    pd.set_option("display.width", 250)
    print(agg.round(4).to_string(index=False))
    print(pd.DataFrame(summ).T.round(4).to_string())
    print(wins)
    print(ms.round(4))
    print(dsum.round(4))


if __name__ == "__main__":
    main()
