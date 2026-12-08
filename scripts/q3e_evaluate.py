"""Q3e -- validation evaluation of the frozen Q3 candidates and residual analysis (D-53).

Each family's selected configuration (results/q3_selected.json, chosen on the training folds) is
fitted once on the whole training partition and scored once on the validation partition: MAE,
RMSE (MPG) and R^2, next to the 5-fold CV means and SDs. Nothing is selected or tuned here. The test
partition stays locked.
The best linear and the best non-linear model are those with the lowest CV RMSE (not validation).
Residual = actual - predicted (MPG): positive = the model underestimates fuel economy.

Outputs: results/tables/q3e_metrics.{csv,tex}, q3e_large_residuals.{csv,tex},
         q3e_residual_groups.{csv,tex}; results/figures/q3e_pred_resid.{pdf,png};
         results/predictions/q3_val.csv; results/q3e_summary.json
Run:  python -m scripts.q3e_evaluate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config, epa, plotting
from src.regressors import FAMILIES, FAMILY_LABEL, LINEAR, describe, fit_counting_warnings, make_model, \
    regression_metrics
from src.tables import save_json, save_table

PRED_DIR = config.RESULTS / "predictions"
N_LARGE = 10
ID_COLS = ["make", "model", "year", "atvType", "displ", "cylinders", "VClass", "trany", "fuelType1"]
Q3A = json.loads((config.RESULTS / "q3a_summary.json").read_text())


def main() -> None:
    selected = json.loads((config.RESULTS / "q3_selected.json").read_text())
    grid = pd.read_csv(config.TABLES / "q3b_grid_results.csv")
    X, y = epa.load_partition("train")
    V, yv, gv = epa.load_partition("val", with_group=True)
    yv = yv.to_numpy()

    preds, rows, n_warn = {}, [], 0
    for fam in FAMILIES:
        s = selected[fam]
        m, w = fit_counting_warnings(make_model(fam, s["params"]), X, y)
        n_warn += w
        preds[fam] = m.predict(V)
        g = grid[(grid.family == fam) & (grid.config_id == s["config_id"])].iloc[0]
        tr = regression_metrics(y, m.predict(X))
        rows.append({"family": fam, "config": describe(fam, s["params"]), **{f"cv_{k}_{q}": g[f"cv_{k}_{q}"]
                     for k in ("mae", "rmse", "r2") for q in ("mean", "sd")},
                     "train_rmse_full": tr["rmse"], **{f"val_{k}": v for k, v in regression_metrics(yv, preds[fam]).items()}})
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q3e_metrics_full.csv", index=False)
    pm = lambda m, s: f"{m:.3f} $\\pm$ {s:.3f}"
    tab = pd.DataFrame({
        "Model": [FAMILY_LABEL[f] for f in res.family], "Configuration": res.config,
        "CV_MAE": [pm(a, b) for a, b in zip(res.cv_mae_mean, res.cv_mae_sd)],
        "CV_RMSE": [pm(a, b) for a, b in zip(res.cv_rmse_mean, res.cv_rmse_sd)],
        "CV_R2": [pm(a, b) for a, b in zip(res.cv_r2_mean, res.cv_r2_sd)],
        "Training_RMSE": res.train_rmse_full.values,
        "Validation_MAE": res.val_mae.values, "Validation_RMSE": res.val_rmse.values,
        "Validation_R2": res.val_r2.values})
    save_table(tab, "q3e_metrics",
               f"Q3 candidates (frozen on the training folds): 5-fold grouped CV on the training partition "
               f"(mean $\\pm$ SD over folds), training error of the final fit on all {len(y):,} training "
               f"vehicles, and one evaluation on the {len(yv):,} validation vehicles. MAE and RMSE in MPG. "
               f"Reference: noise floor of identical predictor rows $\\approx$ {Q3A['noise_floor']['within_sd']:.2f} "
               f"MPG, i.e.\\ $R^2 \\leq$ about {Q3A['noise_floor']['r2_ceiling']:.3f} (Q3a).",
               raw_cols=["CV_MAE", "CV_RMSE", "CV_R2"], size=r"\scriptsize",
               col_format=r"l>{\raggedright\arraybackslash}p{2.9cm}rrrrrrr")
    tex = config.TABLES / "q3e_metrics.tex"
    tex.write_text(tex.read_text().replace(r"\makecell[b]{CV \\ R2}", r"\makecell[b]{CV \\ $R^2$}")
                   .replace(r"\makecell[b]{Validation \\ R2}", r"\makecell[b]{Validation \\ $R^2$}"))

    cv_rmse = res.set_index("family").cv_rmse_mean
    best_lin = cv_rmse[list(LINEAR)].idxmin()
    best_non = cv_rmse[["tree", "rf"]].idxmin()

    # ---- residual analysis on validation --------------------------------------------------
    raw = epa.raw_partition("val", ID_COLS)
    r_lin, r_non = yv - preds[best_lin], yv - preds[best_non]
    # training twins: training vehicles with identical predictor values (training labels only)
    key_tr = pd.util.hash_pandas_object(X[epa.FEATURES], index=False).to_numpy()
    key_v = pd.util.hash_pandas_object(V[epa.FEATURES], index=False).to_numpy()
    twin = pd.DataFrame({"k": key_tr, "y": y.to_numpy()}).groupby("k").y.agg(["size", "mean", "min", "max"])
    # one vehicle per make + baseModel group (its largest |residual|), so that a single model line
    # repeated over many model years does not fill the whole list
    abs_r = pd.Series(np.abs(r_non))
    top_rows = abs_r.groupby(gv.to_numpy()).idxmax()
    order = abs_r[top_rows.to_numpy()].sort_values(ascending=False).index[:N_LARGE].to_numpy()
    big = abs_r > 5
    n_big_group = pd.Series(big.to_numpy()).groupby(gv.to_numpy()).sum()
    n_group = gv.value_counts()
    large = []
    for i in order:
        t = twin.loc[key_v[i]] if key_v[i] in twin.index else None
        large.append({"Vehicle": f"{raw.year[i]} {raw.make[i]} {raw.model[i]}",
                      "Type": "hybrid" if V.is_hybrid[i] else ("FFV" if V.is_ffv[i] else raw.fuelType1[i].replace(" Gasoline", "")),
                      "Engine": f"{raw.displ[i]:g} L, {raw.cylinders[i]:g} cyl" if pd.notna(raw.displ[i]) else "--",
                      "VClass": raw.VClass[i], "Transmission": raw.trany[i],
                      "Actual": yv[i], f"Pred._{FAMILY_LABEL[best_non]}": preds[best_non][i],
                      f"Resid._{FAMILY_LABEL[best_non]}": r_non[i],
                      f"Pred._{FAMILY_LABEL[best_lin]}": preds[best_lin][i], f"Resid._{FAMILY_LABEL[best_lin]}": r_lin[i],
                      "Group_rows (|res.| > 5)": f"{n_group[gv[i]]} ({n_big_group[gv[i]]})",
                      "Training_twins": "--" if t is None else f"{int(t['size'])}: {t['min']:.0f}--{t['max']:.0f}"})
    large = pd.DataFrame(large)
    no_twins = (large["Training_twins"] == "--").all()
    if no_twins:                                  # say it in the caption instead of an empty column
        large = large.drop(columns="Training_twins")
    caption = (f"Large validation residuals of the {FAMILY_LABEL[best_non].lower()}: the {N_LARGE} make + baseModel "
               "groups with the largest absolute residual, one vehicle (the worst) per group (residual = "
               f"actual $-$ predicted, MPG), with the {FAMILY_LABEL[best_lin]} "
               "prediction for comparison. Vehicle identity is taken from the raw file and is descriptive "
               "only. Group rows: validation vehicles of the same make + baseModel group (in brackets: how "
               f"many have $|$residual$|$ $>$ 5 MPG; {int(big.sum())} vehicles in total). ")
    nf = len(epa.FEATURES)
    caption += (f"Training twins: number of training vehicles with exactly the same {nf} predictor values "
                "and the range of their comb08." if not no_twins else
                f"None of these vehicles has a training vehicle with exactly the same {nf} predictor values.")
    save_table(large, "q3e_large_residuals", caption, digits=1, size=r"\scriptsize",
               col_format=r">{\raggedright\arraybackslash}p{3.0cm}l>{\raggedright\arraybackslash}p{1.6cm}"
                          r">{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{1.9cm}rrrrrl"
                          + ("" if no_twins else "l"))

    # residuals by subgroup and by predicted value
    hyb, ffv = V.is_hybrid.to_numpy() == 1, V.is_ffv.to_numpy() == 1
    dsl = V.fuelType1.to_numpy() == "Diesel"
    cvt = V.cvt.to_numpy() == 1
    unseen_make = ~V.make.isin(set(X.make)).to_numpy()
    yr = V.year.to_numpy()
    groups = [("All validation vehicles", np.ones(len(yv), bool)),
              ("Hybrid", hyb), ("Diesel", dsl), ("FFV", ffv), ("CVT gasoline (not hybrid / FFV)", cvt & ~hyb & ~ffv & ~dsl),
              ("Conventional gasoline, not CVT", ~hyb & ~dsl & ~ffv & ~cvt),
              ("Model year < 1995", yr < 1995), ("Model year 1995--2009", (yr >= 1995) & (yr < 2010)),
              ("Model year $\\geq$ 2010", yr >= 2010),
              ("Make not seen in training", unseen_make)]
    p_ref = preds[best_non]
    bands = [(-np.inf, 15), (15, 20), (20, 25), (25, 30), (30, np.inf)]
    for lo, hi in bands:
        lab = (f"Predicted $<$ {hi:.0f} MPG" if lo == -np.inf else
               f"Predicted $\\geq$ {lo:.0f} MPG" if hi == np.inf else f"Predicted {lo:.0f}--{hi:.0f} MPG")
        groups.append((lab, (p_ref >= lo) & (p_ref < hi)))
    grp = []
    for name, m in groups:
        grp.append({"Subgroup": name, "n": int(m.sum()),
                    f"{FAMILY_LABEL[best_non]}_mean resid.": r_non[m].mean(),
                    f"{FAMILY_LABEL[best_non]}_RMSE": np.sqrt(np.mean(r_non[m] ** 2)),
                    f"{FAMILY_LABEL[best_lin]}_mean resid.": r_lin[m].mean(),
                    f"{FAMILY_LABEL[best_lin]}_RMSE": np.sqrt(np.mean(r_lin[m] ** 2)),
                    "Actual_mean": yv[m].mean()})
    grp = pd.DataFrame(grp)
    save_table(grp, "q3e_residual_groups",
               f"Validation residuals by vehicle type, model year, unseen make and predicted value of the "
               f"{FAMILY_LABEL[best_non].lower()} (residual "
               "= actual $-$ predicted, MPG). Mean residual $>$ 0: fuel economy underestimated on average. "
               "Each block between rules (vehicle type, model year, predicted value) partitions the "
               "validation set; the unseen-make row is a separate subset.", raw_cols=["Subgroup"], size=r"\scriptsize",
               col_format=r">{\raggedright\arraybackslash}p{4.6cm}rrrrrr", midrule_after=[0, 5, 8, 9])

    pd.DataFrame({"row": np.arange(len(yv)), "y": yv, **preds}).to_csv(PRED_DIR / "q3_val.csv", index=False)
    figure(yv, preds, best_lin, best_non, hyb)
    summary = {"best_linear_by_cv": best_lin, "best_nonlinear_by_cv": best_non, "convergence_warnings": n_warn,
               "validation": res.set_index("family")[["val_mae", "val_rmse", "val_r2"]].to_dict(orient="index"),
               "share_abs_resid_gt_3": {f: float(np.mean(np.abs(yv - preds[f]) > 3)) for f in (best_lin, best_non)},
               "large_residual_rows": [int(i) for i in order], "n_abs_resid_gt_5": int(big.sum()),
               "groups_abs_resid_gt_5": n_big_group[n_big_group > 0].sort_values(ascending=False).to_dict()}
    save_json(summary, "q3e_summary")
    pd.set_option("display.width", 260, "display.max_colwidth", 40)
    print(tab.to_string(index=False), "\n")
    print(large.round(1).to_string(index=False), "\n")
    print(grp.round(2).to_string(index=False), "\n")
    print(json.dumps(summary, indent=1, default=float))


def figure(yv, preds, best_lin, best_non, hyb) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 8.0))
    lim = (5, 62)
    for row, fam in enumerate([best_lin, best_non]):
        p = preds[fam]
        r = yv - p
        m = regression_metrics(yv, p)
        for grp, sel, col, lab in [("other", ~hyb, plotting.SERIES[0], "conventional / FFV / diesel"),
                                   ("hybrid", hyb, plotting.SERIES[1], "hybrid")]:
            axes[row, 0].scatter(yv[sel], p[sel], s=5, alpha=0.35, color=col, lw=0, label=lab)
            axes[row, 1].scatter(p[sel], r[sel], s=5, alpha=0.35, color=col, lw=0, label=lab)
        axes[row, 0].plot(lim, lim, color=plotting.TEXT_2, lw=1, ls="--")
        axes[row, 0].set(xlim=lim, ylim=lim, xlabel="actual comb08 (MPG)", ylabel="predicted comb08 (MPG)",
                         title=f"{FAMILY_LABEL[fam]}: predicted vs actual\n"
                               f"validation RMSE {m['rmse']:.2f}, MAE {m['mae']:.2f}, $R^2$ {m['r2']:.3f}")
        axes[row, 0].set_aspect("equal")
        axes[row, 1].axhline(0, color=plotting.TEXT_2, lw=1, ls="--")
        axes[row, 1].set(xlim=lim, xlabel="predicted comb08 (MPG)", ylabel="residual = actual $-$ predicted (MPG)",
                         title=f"{FAMILY_LABEL[fam]}: residuals vs predicted")
    ymax = max(abs(yv - preds[f]).max() for f in (best_lin, best_non)) * 1.05
    for ax in axes[:, 1]:
        ax.set_ylim(-ymax, ymax)
    h = [plt.Line2D([], [], ls="", marker="o", ms=5, color=c) for c in (plotting.SERIES[0], plotting.SERIES[1])]
    l = ["conventional / FFV / diesel", "hybrid"]
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    plotting.save(fig, "q3e_pred_resid")


if __name__ == "__main__":
    main()
