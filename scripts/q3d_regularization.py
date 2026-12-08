"""Q3d -- Ridge vs Lasso: regularisation strength, shrinkage, sparsity, correlated predictors (D-53).

alpha is tuned in Q3b (5 grouped training folds, lowest mean held-out RMSE; results/q3_selected.json).
Here, on the training partition only:
  * CV curves (training-fold and held-out RMSE vs alpha) from q3b_grid_results.csv;
  * regularisation paths: Ridge and Lasso refitted on the whole training partition for every alpha
    of the grid (standardised design, drop = None), coefficients recorded;
  * correlated pairs displ-cylinders and year-gears: coefficients along the paths and their spread
    over the five fold fits (OLS vs selected Ridge vs selected Lasso).
Coefficients are per training-SD change of the predictor (all columns standardised), in MPG.

Outputs: results/tables/q3d_shrinkage.{csv,tex}, q3d_coefficients.{csv,tex}, q3d_paths.csv;
         results/figures/q3d_cv_curves.{pdf,png}, q3d_paths.{pdf,png}; results/q3d_summary.json
Run:  python -m scripts.q3d_regularization
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config, epa, plotting
from src.regressors import (BINARY, CONTINUOUS, LASSO_ALPHAS, RIDGE_ALPHAS, fit_counting_warnings,
                            make_model)
from src.tables import save_json, save_table

PAIRS = [("displ", "cylinders"), ("year", "gears")]
SHOWN = CONTINUOUS + BINARY


def coefs(model) -> pd.Series:
    names = model[:-1].get_feature_names_out()
    return pd.Series(model[-1].coef_ + 0.0, index=names)       # + 0.0 turns -0.0 into 0.0


def main() -> None:
    X, y = epa.load_partition("train")
    folds = epa.cv_splits()
    selected = json.loads((config.RESULTS / "q3_selected.json").read_text())
    grid = pd.read_csv(config.TABLES / "q3b_grid_results.csv")
    a_ridge, a_lasso = selected["ridge"]["params"]["alpha"], selected["lasso"]["params"]["alpha"]

    # ---- regularisation paths on the whole training partition -----------------------------
    path_rows, n_warn, full = [], 0, {"ridge": {}, "lasso": {}}
    for fam, alphas in (("ridge", RIDGE_ALPHAS), ("lasso", LASSO_ALPHAS)):
        for a in alphas:
            m, w = fit_counting_warnings(make_model(fam, {"alpha": float(a)}), X, y)
            n_warn += w
            c = coefs(m)
            full[fam][float(a)] = c
            path_rows.append({"family": fam, "alpha": float(a), "nonzero": int((c != 0).sum()),
                              "n_coef": len(c), "l1": float(c.abs().sum()), "l2": float(np.sqrt((c ** 2).sum())),
                              **{f"coef_{k}": c[k] for k in SHOWN}, "warnings": w})
    paths = pd.DataFrame(path_rows)
    paths.to_csv(config.TABLES / "q3d_paths.csv", index=False)

    # CV metrics per alpha (from Q3b)
    cv = grid[grid.family.isin(["ridge", "lasso"])].copy()
    cv["alpha"] = [json.loads(p)["alpha"] for p in cv.params]
    paths = paths.merge(cv[["family", "alpha", "cv_rmse_mean", "cv_rmse_sd", "train_rmse_mean"]],
                        on=["family", "alpha"], how="left")
    assert paths.cv_rmse_mean.notna().all()

    # ---- shrinkage / sparsity table at selected alphas -------------------------------------
    def pick(fam, wanted):
        p = paths[paths.family == fam]
        idx = sorted({int((p.alpha - w).abs().idxmin()) for w in wanted})
        return p.loc[idx]
    sel_r = pick("ridge", [1e-3, 1, 10, 100, a_ridge, 1e3, 1e4, 1e5])
    sel_l = pick("lasso", [3.16e-4, 1e-3, 1e-2, a_lasso, 0.1, 0.316, 1, 3.16])
    shr = pd.concat([sel_r, sel_l])
    sh = pd.DataFrame({
        "Model": ["Ridge" if f == "ridge" else "Lasso" for f in shr.family],
        "alpha": [f"{a:.3g}" + (" (selected)" if a == (a_ridge if f == "ridge" else a_lasso) else "")
                  for f, a in zip(shr.family, shr.alpha)],
        "CV_RMSE": shr.cv_rmse_mean.values, "Train-fold_RMSE": shr.train_rmse_mean.values,
        "Non-zero_coefficients": [f"{n} / {t}" for n, t in zip(shr.nonzero, shr.n_coef)],
        "L2 norm_of coefficients": shr.l2.values,
        "displ": shr.coef_displ.values, "cylinders": shr.coef_cylinders.values,
        "year": shr.coef_year.values, "gears": shr.coef_gears.values})
    save_table(sh, "q3d_shrinkage",
               "Shrinkage and sparsity along the regularisation paths (training partition). CV RMSE: mean "
               "held-out RMSE over the 5 grouped folds (Q3b); coefficients and counts: model refitted on "
               "the whole training partition. All columns standardised, so a coefficient is the change in "
               "comb08 (MPG) per training SD of the predictor. The alpha scales of Ridge and Lasso are not "
               "comparable (scikit-learn: Ridge penalises $\\alpha\\lVert w\\rVert_2^2$ next to the summed "
               "squared error, Lasso $\\alpha\\lVert w\\rVert_1$ next to the mean squared error / 2).",
               size=r"\scriptsize", midrule_after=[len(sel_r) - 1])

    # ---- coefficients and their fold-to-fold spread (OLS vs selected Ridge / Lasso) --------
    fits = {"OLS": ("ols", {}), "Ridge": ("ridge", {"alpha": a_ridge}), "Lasso": ("lasso", {"alpha": a_lasso})}
    full_c, fold_c = {}, {}
    for lab, (fam, p) in fits.items():
        m, w = fit_counting_warnings(make_model(fam, p), X, y)
        n_warn += w
        full_c[lab] = coefs(m)
        per = []
        for tr, _ in folds:
            m, w = fit_counting_warnings(make_model(fam, p), X.iloc[tr], y.iloc[tr])
            n_warn += w
            per.append(coefs(m)[SHOWN])
        fold_c[lab] = pd.DataFrame(per)
    corr = X[CONTINUOUS].corr(method="spearman")
    rows = []
    for f in SHOWN:
        row = {"Predictor": f}
        for lab in fits:
            row[f"{lab}_coef."] = full_c[lab][f]
        for lab in fits:
            row[f"{lab}_fold SD"] = fold_c[lab][f].std(ddof=1)
        rows.append(row)
    for name, fn in [("non-zero coefficients", lambda c: f"{int((c != 0).sum())} / {len(c)}"),
                     ("L2 norm (all coefficients)", lambda c: f"{np.sqrt((c ** 2).sum()):.3f}")]:
        rows.append({"Predictor": name, **{f"{lab}_coef.": fn(full_c[lab]) for lab in fits}})
    ct = pd.DataFrame(rows)
    for c in ct.columns[1:]:
        ct[c] = [v if isinstance(v, str) else (f"{v:.3f}" if pd.notna(v) else "--") for v in ct[c]]
    save_table(ct, "q3d_coefficients",
               f"Coefficients of the continuous and binary predictors (MPG per training SD) for OLS, Ridge "
               f"($\\alpha$ = {a_ridge:g}) and Lasso ($\\alpha$ = {a_lasso:g}), fitted on the whole training "
               "partition, and their SD over the five grouped fold fits (stability). OLS uses one-hot "
               "columns with the first level dropped (Ridge / Lasso: all levels), so only the predictors "
               "listed here are directly comparable; the last two rows count all coefficients of each model. "
               f"Correlated pairs (training Spearman): displ--cylinders {corr.loc['displ', 'cylinders']:.2f}, "
               f"year--gears {corr.loc['year', 'gears']:.2f}.",
               size=r"\scriptsize", midrule_after=[len(SHOWN) - 1])

    figures(paths, full, a_ridge, a_lasso)
    summary = {"selected_alpha": {"ridge": a_ridge, "lasso": a_lasso}, "convergence_warnings_q3d": n_warn,
               "spearman": {f"{a}-{b}": corr.loc[a, b] for a, b in PAIRS},
               "selected_nonzero": {"ridge": int((full_c["Ridge"] != 0).sum()),
                                    "lasso": int((full_c["Lasso"] != 0).sum()),
                                    "n_coef": int(len(full_c["Lasso"]))},
               "lasso_zeroed_at_selected": sorted(full_c["Lasso"].index[full_c["Lasso"] == 0].tolist()),
               "fold_sd": {lab: fold_c[lab].std(ddof=1).round(4).to_dict() for lab in fits}}
    save_json(summary, "q3d_summary")
    pd.set_option("display.width", 250)
    print(sh.round(3).to_string(index=False), "\n")
    print(ct.to_string(index=False), "\n")
    print(json.dumps(summary, indent=1, default=float))


def figures(paths, full, a_ridge, a_lasso) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    # (1) CV curves
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.3), sharey=True)
    for ax, fam, a_sel in [(axes[0], "ridge", a_ridge), (axes[1], "lasso", a_lasso)]:
        p = paths[paths.family == fam]
        ax.plot(p.alpha, p.train_rmse_mean, color=plotting.SERIES[0], marker="o", ms=3, label="training (fitting folds)")
        ax.plot(p.alpha, p.cv_rmse_mean, color=plotting.SERIES[1], marker="o", ms=3, label="CV validation (held-out fold)")
        ax.fill_between(p.alpha, p.cv_rmse_mean - p.cv_rmse_sd, p.cv_rmse_mean + p.cv_rmse_sd,
                        color=plotting.SERIES[1], alpha=0.18, lw=0)
        ax.axvline(a_sel, color=plotting.TEXT_2, ls="--", lw=0.8)
        ax.text(a_sel, 0.97, f" selected\n alpha = {a_sel:g}", transform=ax.get_xaxis_transform(), va="top",
                fontsize=7.5, color=plotting.TEXT)
        ax.set_xscale("log"); ax.set(xlabel="alpha (log scale)", title="Ridge" if fam == "ridge" else "Lasso")
    axes[0].set_ylabel("RMSE (MPG)")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=8)
    plotting.save(fig, "q3d_cv_curves")

    # (2) coefficient paths + Lasso sparsity
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.6), gridspec_kw={"width_ratios": [1.15, 1.15, 0.8]})
    styles = {"displ": (plotting.SERIES[0], "-"), "cylinders": (plotting.SERIES[0], "--"),
              "year": (plotting.SERIES[1], "-"), "gears": (plotting.SERIES[1], "--")}
    for ax, fam, a_sel in [(axes[0], "ridge", a_ridge), (axes[1], "lasso", a_lasso)]:
        al = sorted(full[fam])
        M = pd.DataFrame({a: full[fam][a] for a in al}).T          # rows alpha, columns coefficients
        for c in M.columns:
            if c not in styles:
                ax.plot(al, M[c], color="#c8c8c8", lw=0.6, zorder=1)
        for c, (col, ls) in styles.items():
            ax.plot(al, M[c], color=col, ls=ls, lw=1.8, zorder=3, label=c)
        ax.axvline(a_sel, color=plotting.TEXT_2, ls="--", lw=0.8)
        ax.axhline(0, color=plotting.TEXT_2, lw=0.6)
        ax.set_xscale("log")
        ax.set(xlabel="alpha (log scale)", title=f"{'Ridge' if fam == 'ridge' else 'Lasso'} coefficient path")
    axes[0].set_ylabel("coefficient (MPG per SD)")
    p = paths[paths.family == "lasso"]
    axes[2].plot(p.alpha, p.nonzero, color=plotting.SERIES[0], marker="o", ms=3)
    axes[2].axvline(a_lasso, color=plotting.TEXT_2, ls="--", lw=0.8)
    axes[2].set_xscale("log")
    axes[2].set(xlabel="alpha (log scale)", ylabel="non-zero coefficients", title="Lasso sparsity",
                ylim=(0, p.n_coef.max() + 5))
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(h + [plt.Line2D([], [], color="#c8c8c8", lw=1)], l + ["other columns"], loc="upper center",
               ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=8,
               title="correlated pairs: displ / cylinders (blue), year / gears (orange)", title_fontsize=8)
    plotting.save(fig, "q3d_paths")


if __name__ == "__main__":
    main()
