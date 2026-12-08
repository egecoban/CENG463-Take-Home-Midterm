"""Q3c -- underfitting and overfitting: complexity curves on the training folds (D-53).

Two complexity axes, each evaluated on the five stored grouped training folds (validation stays
untouched until Q3e). For every setting: RMSE and R^2 on the fitting folds ("training") and on the
held-out fold ("CV validation"), mean and SD over the five folds.
  (a) decision tree, max_depth = 1 ... 30 and unlimited (other settings at their defaults);
  (b) OLS with polynomial terms of degree 1 ... 6 on the four continuous predictors only
      (median imputation -> StandardScaler -> PolynomialFeatures -> StandardScaler), categoricals
      one-hot with the first level dropped, binaries as is.

Outputs: results/tables/q3c_complexity.{csv,tex}, q3c_complexity_full.csv;
         results/figures/q3c_complexity_curves.{pdf,png}; results/q3c_summary.json
Run:  python -m scripts.q3c_complexity
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config, epa, plotting
from src.regressors import make_model, regression_metrics
from src.tables import save_json, save_table

DEPTHS = list(range(1, 31)) + [None]
DEGREES = [1, 2, 3, 4, 5, 6]   # 5-6 added after the first run (D-55) to show the turning point;
                               # training CV only, validation / test untouched
TABLE_DEPTHS = [1, 2, 4, 6, 8, 10, 12, 15, 20, 25, 30, "unlimited"]
NOISE_FLOOR = json.loads((config.RESULTS / "q3a_summary.json").read_text())["noise_floor"]["within_sd"]


def one_fold(kind: str, value, X, y, tr, te) -> dict:
    if kind == "tree":
        model = make_model("tree", {"max_depth": value})
    else:
        model = make_model("ols", poly_degree=value)
    model.fit(X.iloc[tr], y.iloc[tr])
    a = regression_metrics(y.iloc[tr], model.predict(X.iloc[tr]))
    b = regression_metrics(y.iloc[te], model.predict(X.iloc[te]))
    extra = {}
    if kind == "tree":
        extra = {"leaves": model[-1].get_n_leaves(), "depth_reached": model[-1].get_depth()}
    else:
        extra = {"n_columns": model[-1].coef_.shape[0]}
    return {"train_rmse": a["rmse"], "train_r2": a["r2"], "cv_rmse": b["rmse"], "cv_r2": b["r2"], **extra}


def main() -> None:
    X, y = epa.load_partition("train")
    folds = epa.cv_splits()
    jobs = [("tree", d) for d in DEPTHS] + [("poly", g) for g in DEGREES]
    out = Parallel(n_jobs=-1)(delayed(one_fold)(k, v, X, y, tr, te) for k, v in jobs for tr, te in folds)
    rows = []
    for i, (k, v) in enumerate(jobs):
        df = pd.DataFrame(out[i * len(folds):(i + 1) * len(folds)])
        row = {"curve": k, "setting": "unlimited" if v is None else v,
               "cv_rmse_folds": [round(float(r), 3) for r in df.cv_rmse]}
        for c in ["train_rmse", "cv_rmse", "train_r2", "cv_r2"]:
            row[f"{c}_mean"], row[f"{c}_sd"] = df[c].mean(), df[c].std(ddof=1)
        for c in ("leaves", "depth_reached", "n_columns"):
            if c in df:
                row[f"{c}_mean"] = df[c].mean()
        rows.append(row)
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q3c_complexity_full.csv", index=False)

    # smallest training RMSE any model can reach on its fitting rows: rows with identical predictors
    # but different comb08 cannot be separated; computed on each fold's fitting rows (same basis as
    # the "training" column) and averaged over the folds
    key = pd.util.hash_pandas_object(X[epa.FEATURES], index=False).to_numpy()
    def floor_rmse(rows):
        yy = y.iloc[rows].reset_index(drop=True)
        return float(np.sqrt(((yy - yy.groupby(key[rows]).transform("mean")) ** 2).mean()))
    min_train_rmse = float(np.mean([floor_rmse(tr) for tr, _ in folds]))
    tree = res[res.curve == "tree"].reset_index(drop=True)
    poly = res[res.curve == "poly"].reset_index(drop=True)
    best_tree = tree.loc[tree.cv_rmse_mean.idxmin()]
    best_poly = poly.loc[poly.cv_rmse_mean.idxmin()]

    keep = tree[tree.setting.isin(TABLE_DEPTHS)]
    tab = pd.concat([keep, poly])
    pm = lambda m, s: f"{m:.3f} $\\pm$ {s:.3f}"
    num = lambda v: f"{v:.3f}".replace("-", "$-$")            # typographic minus (negative R^2 at degree 6)
    table = pd.DataFrame({
        "Model": ["Decision tree" if c == "tree" else "Polynomial OLS" for c in tab.curve],
        "Complexity": [f"max_depth = {s}" if c == "tree" else f"degree = {s}" for c, s in zip(tab.curve, tab.setting)],
        "Size": [f"{l:,.0f} leaves" if c == "tree" else f"{n:.0f} columns"
                 for c, l, n in zip(tab.curve, tab.get("leaves_mean"), tab.get("n_columns_mean"))],
        "Training_RMSE": [pm(m, s) for m, s in zip(tab.train_rmse_mean, tab.train_rmse_sd)],
        "CV-validation_RMSE": [pm(m, s) for m, s in zip(tab.cv_rmse_mean, tab.cv_rmse_sd)],
        "Gap_(CV $-$ train)": [num(v) for v in tab.cv_rmse_mean.values - tab.train_rmse_mean.values],
        "Training_$R^2$": [num(v) for v in tab.train_r2_mean], "CV-validation_$R^2$": [num(v) for v in tab.cv_r2_mean]})
    save_table(table, "q3c_complexity",
               "Complexity curves on the training partition (5 grouped folds; mean $\\pm$ SD over folds; "
               "RMSE in MPG). Training: error on the four fitting folds; CV validation: error on the "
               "held-out fold. Decision tree: max\\_depth varied, other settings at their defaults "
               "(min\\_samples\\_leaf = 1); polynomial OLS: degree of the terms of the four continuous "
               f"predictors. Reference: noise floor of identical predictor rows $\\approx$ {NOISE_FLOOR:.2f} "
               "MPG for new vehicles (Q3a); on its own fitting rows a model that memorises every "
               f"predictor combination can reach {min_train_rmse:.2f} MPG (mean over the folds; only the "
               "spread among identical rows remains). Degrees 5 and 6 were added after the first run "
               "(which stopped at 4) to show where the held-out error turns; like all rows here they use "
               "only the training folds (validation and test untouched).", raw_cols=["Training_RMSE", "CV-validation_RMSE", "Gap_(CV $-$ train)", "Training_$R^2$",
                                                     "CV-validation_$R^2$"], size=r"\scriptsize",
               midrule_after=[len(keep) - 1])
    tex = config.TABLES / "q3c_complexity.tex"     # restore math in escaped headers
    tex.write_text(tex.read_text().replace(r"\$R\textasciicircum{}2\$", r"$R^2$").replace(r"\$-\$", r"$-$"))

    figure(tree, poly, best_tree, best_poly)
    summary = {"tree_best_depth": best_tree.setting, "tree_best_cv_rmse": best_tree.cv_rmse_mean,
               "tree_unlimited": tree.iloc[-1].to_dict(), "poly_best_degree": int(best_poly.setting),
               "poly": poly.to_dict(orient="records"), "noise_floor": NOISE_FLOOR,
               "min_training_rmse_fitting_folds_mean": min_train_rmse}
    save_json(summary, "q3c_summary")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))


def figure(tree, poly, best_tree, best_poly) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.8, 3.9), gridspec_kw={"width_ratios": [1.5, 1.1]})
    xpos = lambda s: 33.0 if s == "unlimited" else float(s)
    x_t = np.array([xpos(s) for s in tree.setting])
    x_p = poly.setting.astype(float).to_numpy()
    # panel (b): axis set by degrees 1-5; only points that really exceed it are drawn off scale
    top = float((poly.cv_rmse_mean + poly.cv_rmse_sd)[poly.setting.astype(int) <= 5].max()) * 1.12
    ok = (poly.cv_rmse_mean <= top).to_numpy()
    for ax, x, d in [(a1, x_t, tree), (a2, x_p, poly)]:
        for i, (col, lab) in enumerate([("train_rmse", "training (fitting folds)"),
                                        ("cv_rmse", "CV validation (held-out fold)")]):
            m, s = d[f"{col}_mean"].to_numpy(), d[f"{col}_sd"].to_numpy()
            keep = np.ones(len(x), bool) if (ax is a1 or col == "train_rmse") else ok
            ax.plot(x[keep], m[keep], color=plotting.SERIES[i], lw=2, marker="o", ms=3.5, label=lab)
            ax.fill_between(x[keep], (m - s)[keep], (m + s)[keep], color=plotting.SERIES[i], alpha=0.18, lw=0)
            if not keep.all():                               # dashed segment towards the off-scale point
                j = np.where(keep)[0][-1]
                ax.plot([x[j], x[-1]], [m[j], top * 0.985], color=plotting.SERIES[i], lw=1.4, ls="--")
        ax.axhline(NOISE_FLOOR, color=plotting.TEXT_2, ls=":", lw=1.2,
                   label=f"noise floor of identical predictor rows ({NOISE_FLOOR:.2f})")
        ax.set_ylabel("RMSE (MPG)"); ax.set_ylim(0, None)
    a1.axvline(xpos(best_tree.setting), color=plotting.TEXT_2, lw=0.8, ls="--")
    a1.annotate(f"lowest CV RMSE\nmax_depth = {best_tree.setting}", (xpos(best_tree.setting), best_tree.cv_rmse_mean),
                xytext=(8, 40), textcoords="offset points", fontsize=7.5, color=plotting.TEXT,
                arrowprops={"arrowstyle": "-", "color": plotting.TEXT_2, "lw": 0.8})
    ticks = [1, 5, 10, 15, 20, 25, 30, 33]
    a1.set_xticks(ticks, [str(t) for t in ticks[:-1]] + ["none"])
    a1.set(xlabel="max_depth (none = unlimited)", title="(a) Decision tree: depth")
    # panel (b): y axis clipped so that degrees 1-5 stay readable; degree 6 is labelled at the top
    a2.set_ylim(0, top)
    last = poly.iloc[-1]
    if last.cv_rmse_mean > top:
        a2.plot([x_p[-1]], [top * 0.985], marker="^", ms=7, color=plotting.SERIES[1], clip_on=False, zorder=5)
        folds = ", ".join(f"{v:.1f}" for v in last.cv_rmse_folds)
        a2.annotate(f"degree {int(last.setting)}: CV RMSE {last.cv_rmse_mean:.1f} $\\pm$ {last.cv_rmse_sd:.1f}\n"
                    f"(off scale; folds: {folds})", (x_p[-1], top * 0.985), xytext=(x_p[-2] - 0.15, top * 0.93),
                    textcoords="data", ha="right", va="top", fontsize=7.2, color=plotting.TEXT,
                    bbox={"fc": "white", "ec": "none", "pad": 1.5},
                    arrowprops={"arrowstyle": "-", "color": plotting.TEXT_2, "lw": 0.8})
    a2.axvline(float(best_poly.setting), color=plotting.TEXT_2, lw=0.8, ls="--")
    a2.text(float(best_poly.setting), 0.04, f" lowest CV RMSE\n degree = {int(best_poly.setting)}",
            transform=a2.get_xaxis_transform(), fontsize=7.2, color=plotting.TEXT)
    a2.set_xticks(x_p, [f"{int(v)}\n({c:.0f} cols)" for v, c in zip(x_p, poly.n_columns_mean)])
    a2.set(xlabel="polynomial degree of the continuous predictors", title="(b) OLS: polynomial degree")
    handles, labs = a1.get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(handles, labs, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.0), fontsize=8)
    fig.text(0.5, -0.09, "Lines: mean over the 5 grouped training folds; bands: $\\pm$ 1 SD.", ha="center",
             fontsize=8, color=plotting.TEXT_2)
    plotting.save(fig, "q3c_complexity_curves")


if __name__ == "__main__":
    main()
