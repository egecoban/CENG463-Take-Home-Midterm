"""Q5c -- paired bootstrap confidence intervals for model differences (D-64, D-65).

Primary: validation set (n = 1,821 patients the frozen models never saw; thresholds frozen on the
training OOF). Secondary: training OOF predictions (n = 5,463), with two caveats: the thresholds
were chosen on these same OOF probabilities (Macro-F1 is optimistic), and each OOF probability
comes from one of five fold models (pooled AUC / AP mix five models).

Sampling unit: the patient. One resample draws n patients with replacement; every model and
metric is scored on the same resampled patients, so the difference keeps the pairing (the two
models' errors on the same patient are correlated). B = 10,000 resamples per data set, drawn in
20 chunks of 500 with default_rng([463, chunk]) (the same rule on each data set).

Metrics: Macro-F1 at each model's frozen threshold, ROC-AUC, PR-AUC (average precision). They are
computed from resample counts (patient weights) with vectorised formulas that equal scikit-learn's
on the resampled rows; this is asserted on the first resamples.

Intervals: 95 % percentile (main) and basic (2 * estimate - quantiles) on the same resamples;
BCa only for the validation Macro-F1 differences, via scipy.stats.bootstrap (its own resamples).
No multiplicity correction: one primary comparison (RF - LR); the other pairs are secondary.

Outputs: results/tables/q5c_bootstrap.{csv,tex}, q5c_model_ci.{csv,tex} (+ _full.csv raw)
         results/figures/q5c_bootstrap.{pdf,png}; results/q5c_summary.json
Run:  python -m scripts.q5c_bootstrap
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import config, plotting
from src.candidates import CANDIDATES, SHORT, frozen
from src.tables import save_json, save_table

B, CHUNK, SEED = 10_000, 500, 463
PAIRS = [("rf", "lr"), ("rf", "gb"), ("rf", "tree")]   # first = primary
METRICS = ["macro_f1", "roc_auc", "pr_auc"]
METRIC_LABEL = {"macro_f1": "Macro-F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
PRED_DIR = config.RESULTS / "predictions"


def counts(rng, n: int, c: int) -> tuple[np.ndarray, np.ndarray]:
    idx = rng.integers(0, n, size=(c, n))
    w = np.bincount((idx + np.arange(c)[:, None] * n).ravel(), minlength=c * n).reshape(c, n)
    return idx, w.astype(float)


class WeightedScorer:
    """Macro-F1 at t, ROC-AUC and average precision of one model for a matrix of patient weights."""

    def __init__(self, y: np.ndarray, p: np.ndarray, t: float):
        self.y, self.t = y.astype(float), t
        pred = (p >= t).astype(float)
        self.cells = np.column_stack([self.y * pred, (1 - self.y) * pred, self.y * (1 - pred),
                                      (1 - self.y) * (1 - pred)])           # tp, fp, fn, tn
        self.order = np.argsort(-p, kind="stable")
        ps = p[self.order]
        self.starts = np.r_[0, np.flatnonzero(np.diff(ps) != 0) + 1]      # groups of tied scores
        self.yo = self.y[self.order]

    def __call__(self, w: np.ndarray) -> dict:
        tp, fp, fn, tn = (w @ self.cells).T
        with np.errstate(invalid="ignore", divide="ignore"):
            f1_1 = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
            f1_0 = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        wo = w[:, self.order]
        gp = np.add.reduceat(wo * self.yo, self.starts, axis=1)
        gn = np.add.reduceat(wo * (1 - self.yo), self.starts, axis=1)
        TP, FP = np.cumsum(gp, axis=1), np.cumsum(gn, axis=1)
        WP, WN = TP[:, -1], FP[:, -1]
        assert (WP > 0).all() and (WN > 0).all(), "a resample without one of the classes"
        auc = (gp * (WN[:, None] - FP + 0.5 * gn)).sum(axis=1) / (WP * WN)
        with np.errstate(invalid="ignore", divide="ignore"):
            prec = np.where(TP + FP > 0, TP / (TP + FP), 0.0)
        ap = (gp * prec).sum(axis=1) / WP
        return {"macro_f1": (f1_0 + f1_1) / 2, "roc_auc": auc, "pr_auc": ap}


def run(y: np.ndarray, P: dict, thr: dict) -> tuple[dict, dict, int]:
    """Point estimates and B bootstrap replicates for every model and metric."""
    n = len(y)
    scorers = {f: WeightedScorer(y, P[f], thr[f]) for f in CANDIDATES}
    point = {f: {k: float(v[0]) for k, v in scorers[f](np.ones((1, n))).items()} for f in CANDIDATES}
    for f in CANDIDATES:                                    # the formulas equal scikit-learn's
        assert abs(point[f]["macro_f1"] - f1_score(y, (P[f] >= thr[f]).astype(int), average="macro")) < 1e-12
        assert abs(point[f]["roc_auc"] - roc_auc_score(y, P[f])) < 1e-12
        assert abs(point[f]["pr_auc"] - average_precision_score(y, P[f])) < 1e-12
    reps = {f: {k: np.empty(B) for k in METRICS} for f in CANDIDATES}
    checked = 0
    for c in range(B // CHUNK):
        idx, w = counts(np.random.default_rng([SEED, c]), n, CHUNK)
        for f in CANDIDATES:
            out = scorers[f](w)
            for k in METRICS:
                reps[f][k][c * CHUNK:(c + 1) * CHUNK] = out[k]
            if c == 0:                                      # resampled rows vs counts: identical
                for j in range(3):
                    yy, pp = y[idx[j]], P[f][idx[j]]
                    assert abs(out["macro_f1"][j] - f1_score(yy, (pp >= thr[f]).astype(int), average="macro")) < 1e-12
                    assert abs(out["roc_auc"][j] - roc_auc_score(yy, pp)) < 1e-12
                    assert abs(out["pr_auc"][j] - average_precision_score(yy, pp)) < 1e-12
                    checked += 1
    return point, reps, checked


def interval(est: float, r: np.ndarray) -> dict:
    lo, hi = np.quantile(r, [0.025, 0.975])
    return {"estimate": est, "pct_lo": lo, "pct_hi": hi, "basic_lo": 2 * est - hi, "basic_hi": 2 * est - lo,
            "boot_sd": r.std(ddof=1), "boot_mean": r.mean()}


def main() -> None:
    fr = frozen()
    thr = {f: fr[f]["threshold"] for f in CANDIDATES}
    data = {"validation": pd.read_csv(PRED_DIR / "q5_val.csv"), "oof": pd.read_csv(PRED_DIR / "q5_oof.csv")}
    rows, model_rows, checks, timing = [], [], {}, {}
    reps_all = {}
    for ds, df in data.items():
        y = df.y.to_numpy()
        P = {f: df[f].to_numpy() for f in CANDIDATES}
        t0 = time.perf_counter()
        point, reps, checks[ds] = run(y, P, thr)
        timing[ds] = time.perf_counter() - t0
        reps_all[ds] = reps
        for f in CANDIDATES:
            for k in METRICS:
                model_rows.append({"dataset": ds, "family": f, "metric": k, **interval(point[f][k], reps[f][k])})
        for a, b in PAIRS:
            for k in METRICS:
                d = reps[a][k] - reps[b][k]
                est = point[a][k] - point[b][k]
                row = {"dataset": ds, "pair": f"{a}-{b}", "metric": k, "n": len(y), **interval(est, d),
                       "share_resamples_a_better": float((d > 0).mean()),
                       "corr_a_b": float(np.corrcoef(reps[a][k], reps[b][k])[0, 1]),
                       "unpaired_sd": float(np.sqrt(reps[a][k].var(ddof=1) + reps[b][k].var(ddof=1)))}
                rows.append(row)
    res = pd.DataFrame(rows)

    # ---- BCa for the validation Macro-F1 differences (scipy's own resamples) ---------------------------
    val = data["validation"]
    yv = val.y.to_numpy()
    bca = {}
    for a, b in PAIRS:
        ta, tb = thr[a], thr[b]

        def stat(y, pa, pb):
            return (f1_score(y, (pa >= ta).astype(int), average="macro")
                    - f1_score(y, (pb >= tb).astype(int), average="macro"))

        t0 = time.perf_counter()
        r = stats.bootstrap((yv, val[a].to_numpy(), val[b].to_numpy()), stat, paired=True, vectorized=False,
                            n_resamples=B, method="BCa", confidence_level=0.95,
                            rng=np.random.default_rng(SEED))
        bca[f"{a}-{b}"] = {"lo": float(r.confidence_interval.low), "hi": float(r.confidence_interval.high),
                           "seconds": time.perf_counter() - t0}
    res["bca_lo"] = [bca[p]["lo"] if (ds == "validation" and m == "macro_f1") else np.nan
                     for ds, p, m in zip(res.dataset, res.pair, res.metric)]
    res["bca_hi"] = [bca[p]["hi"] if (ds == "validation" and m == "macro_f1") else np.nan
                     for ds, p, m in zip(res.dataset, res.pair, res.metric)]
    res.to_csv(config.TABLES / "q5c_bootstrap_full.csv", index=False)
    models = pd.DataFrame(model_rows)
    models.to_csv(config.TABLES / "q5c_model_ci_full.csv", index=False)

    # ---- LaTeX: differences --------------------------------------------------------------------------
    fmt = lambda x: f"{x:+.4f}"
    ci = lambda lo, hi: f"[{lo:+.4f}, {hi:+.4f}]"
    tab = pd.DataFrame({
        "Data": ["Validation" if d == "validation" else "OOF (train)" for d in res.dataset],
        "Difference": [f"{SHORT[p.split('-')[0]]} $-$ {SHORT[p.split('-')[1]]}" for p in res.pair],
        "Metric": [METRIC_LABEL[m] for m in res.metric],
        "Estimate": [fmt(x) for x in res.estimate],
        "95% percentile CI": [ci(a, b) for a, b in zip(res.pct_lo, res.pct_hi)],
        "95% basic CI": [ci(a, b) for a, b in zip(res.basic_lo, res.basic_hi)],
        "95% BCa CI": [ci(a, b) if not np.isnan(a) else "" for a, b in zip(res.bca_lo, res.bca_hi)],
        "Boot. SD": res.boot_sd, "Share >0": res.share_resamples_a_better})
    save_table(tab, "q5c_bootstrap",
               f"Paired bootstrap of model differences (sampling unit: patient; B = {B:,} resamples, "
               "seed 463; every model scored on the same resampled patients). Validation (n = 1,821) is "
               "primary; OOF (n = 5,463) is secondary: its thresholds were tuned on the same OOF and its "
               "probabilities come from five fold models. Macro-F1 at the frozen thresholds. "
               "Share $>$0: fraction of resamples in which the first model scores higher (not a p-value). "
               "BCa only for validation Macro-F1. No multiplicity correction.",
               raw_cols=["Difference", "Estimate", "95% percentile CI", "95% basic CI", "95% BCa CI"],
               size=r"\scriptsize", col_format="lllrlllrr")

    mt = models[models.dataset == "validation"].copy()
    wide = {}
    for f in CANDIDATES:
        r = {"Model": SHORT[f]}
        for k in METRICS:
            x = mt[(mt.family == f) & (mt.metric == k)].iloc[0]
            r[METRIC_LABEL[k]] = f"{x.estimate:.3f} [{x.pct_lo:.3f}, {x.pct_hi:.3f}]"
        wide[f] = r
    save_table(pd.DataFrame(wide.values()), "q5c_model_ci",
               "Each candidate's own validation score with its 95\\,\\% percentile bootstrap interval "
               f"(same {B:,} patient resamples as the differences). The single-model intervals overlap "
               "far more than the paired differences suggest, because the models err on the same patients.",
               raw_cols=["Macro-F1", "ROC-AUC", "PR-AUC"], size=r"\small", col_format="lrrr")

    # ---- figure: forest plot of the differences ----------------------------------------------------
    import matplotlib.pyplot as plt
    plotting.setup()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.0), sharey=True, gridspec_kw={"wspace": 0.12})
    ds_style = {"validation": (plotting.SERIES[0], "o", -0.12, "validation (primary)"),
                "oof": (plotting.SERIES[1], "s", 0.12, "training OOF (secondary)")}
    for ax, k in zip(axes, METRICS):
        for i, (a, b) in enumerate(PAIRS):
            for ds, (col, mk, off, lab) in ds_style.items():
                x = res[(res.dataset == ds) & (res.pair == f"{a}-{b}") & (res.metric == k)].iloc[0]
                yy = i + off
                ax.plot([x.pct_lo, x.pct_hi], [yy, yy], color=col, lw=2, solid_capstyle="round")
                ax.plot(x.estimate, yy, mk, color=col, ms=6.5, mec="white", mew=1,
                        label=lab if (i == 0 and k == METRICS[0]) else None)
        ax.axvline(0, color=plotting.TEXT_2, lw=0.9)
        ax.set_title(METRIC_LABEL[k] + (" (frozen thresholds)" if k == "macro_f1" else ""), fontsize=9)
        ax.set_xlabel("difference, 95% percentile CI")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(PAIRS)), [f"{SHORT[a]} − {SHORT[b]}" for a, b in PAIRS])
    axes[0].invert_yaxis()
    axes[0].set_ylim(len(PAIRS) - 0.5, -0.5)
    fig.legend(loc="upper center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.18, top=0.8)
    plotting.save(fig, "q5c_bootstrap")

    save_json({"B": B, "chunk": CHUNK, "seed_rule": "default_rng([463, chunk]) per data set, 20 chunks of 500",
               "sampling_unit": "patient", "pairs": [f"{a}-{b}" for a, b in PAIRS], "primary_pair": "rf-lr",
               "formula_checks_vs_sklearn": checks, "seconds": timing, "bca_validation_macro_f1": bca,
               "differences": res.round(6).to_dict(orient="records")}, "q5c_summary")
    pd.set_option("display.width", 250)
    print(res.round(4).to_string(index=False))
    print(pd.DataFrame(wide.values()).to_string(index=False))
    print(bca, timing)


if __name__ == "__main__":
    main()
