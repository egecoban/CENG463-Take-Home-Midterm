"""Q3b -- regression models and hyper-parameter tuning on the training partition (D-53).

Every configuration of every family (src/regressors.py) is evaluated on the five stored training
folds (unshuffled GroupKFold by make + baseModel, D-52). Selection metric: mean held-out fold RMSE
(MPG); the configuration with the lowest mean is selected per family. Validation and test are not
touched here.

Outputs: results/tables/q3b_grid_results.csv (all configurations, per-fold means / SDs),
         results/tables/q3b_tuning_summary.{csv,tex}, q3b_preprocessing.{csv,tex};
         results/predictions/q3_oof.csv (OOF predictions of the selected configurations);
         results/q3_selected.json
Run:  python -m scripts.q3b_tune
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import config, epa
from src.regressors import (FAMILIES, FAMILY_LABEL, LASSO_ALPHAS, LASSO_MAX_ITER, RF_DEPTHS, RF_LEAVES, RF_MAX_FEATURES,
                            RF_N_ESTIMATORS, RIDGE_ALPHAS, TREE_DEPTHS, TREE_LEAVES, describe,
                            fit_counting_warnings, grid, make_model, preprocessor,
                            regression_metrics)
from src.tables import save_json, save_table

PRED_DIR = config.RESULTS / "predictions"


def fold_result(family: str, params: dict, X, y, tr, te) -> dict:
    t0 = time.perf_counter()
    model, n_warn = fit_counting_warnings(make_model(family, params), X.iloc[tr], y.iloc[tr])
    fit_s = time.perf_counter() - t0
    pred = model.predict(X.iloc[te])
    m_tr = regression_metrics(y.iloc[tr], model.predict(X.iloc[tr]))
    m_te = regression_metrics(y.iloc[te], pred)
    return {"train_rmse": m_tr["rmse"], "train_r2": m_tr["r2"], **{f"cv_{k}": v for k, v in m_te.items()},
            "warnings": n_warn, "fit_s": fit_s, "pred": pred}


def evaluate(family: str, params: dict, X, y, folds, n_jobs: int) -> tuple[dict, np.ndarray]:
    res = Parallel(n_jobs=n_jobs)(delayed(fold_result)(family, params, X, y, tr, te) for tr, te in folds)
    oof = np.empty(len(y))
    for (_, te), r in zip(folds, res):
        oof[te] = r.pop("pred")
    df = pd.DataFrame(res)
    row = {"family": family, "params": json.dumps(params), "description": describe(family, params),
           "convergence_warnings": int(df.warnings.sum()), "fit_s_mean": df.fit_s.mean()}
    for c in ["train_rmse", "train_r2", "cv_mae", "cv_rmse", "cv_r2"]:
        row[f"{c}_mean"], row[f"{c}_sd"] = df[c].mean(), df[c].std(ddof=1)
    row["cv_rmse_folds"] = json.dumps([round(v, 5) for v in df.cv_rmse])
    return row, oof


def design_rank(X) -> dict:
    """Column rank of [intercept | standardised design] on the training partition, with and without
    a dropped reference level (justifies drop = 'first' for OLS)."""
    out = {}
    for drop in (None, "first"):
        Z = preprocessor(drop, True).fit_transform(X)
        A = np.column_stack([np.ones(len(Z)), Z])
        sv = np.linalg.svd(A, compute_uv=False)
        out["none" if drop is None else drop] = {"columns": int(A.shape[1]), "rank": int(np.linalg.matrix_rank(A)),
                                                 "condition_number": float(sv[0] / sv[-1])}
    return out


def main() -> None:
    X, y = epa.load_partition("train")
    folds = epa.cv_splits()
    rows, oofs = [], {}
    for fam in FAMILIES:
        t0 = time.time()
        for cid, params in enumerate(grid(fam)):
            # random forests parallelise over trees; everything else over folds
            row, oof = evaluate(fam, params, X, y, folds, n_jobs=1 if fam == "rf" else config.N_CV_FOLDS)
            rows.append({"config_id": cid, **row})
            oofs[(fam, cid)] = oof
        print(f"{fam}: {len(grid(fam))} configurations in {time.time() - t0:.0f} s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q3b_grid_results.csv", index=False)

    selected, summary, oof_cols = {}, [], {}
    spaces = {"dummy": "--", "ols": "--",
              "ridge": f"alpha: {len(RIDGE_ALPHAS)} values, {RIDGE_ALPHAS[0]:.2g} to {RIDGE_ALPHAS[-1]:.2g} (log-spaced)",
              "lasso": f"alpha: {len(LASSO_ALPHAS)} values, {LASSO_ALPHAS[0]:.2g} to {LASSO_ALPHAS[-1]:.2g} "
                       f"(log-spaced); max_iter {LASSO_MAX_ITER:,}",
              "tree": f"max_depth {TREE_DEPTHS} x min_samples_leaf {TREE_LEAVES}".replace("None", "none"),
              "rf": f"{RF_N_ESTIMATORS} trees; max_depth {RF_DEPTHS} x min_samples_leaf {RF_LEAVES} x "
                    f"max_features {RF_MAX_FEATURES}".replace("None", "none").replace("'", "")}
    for fam in FAMILIES:
        g = res[res.family == fam]
        best = g.loc[g.cv_rmse_mean.idxmin()]
        params = json.loads(best.params)
        selected[fam] = {"config_id": int(best.config_id), "params": params,
                         "cv_rmse_mean": best.cv_rmse_mean, "cv_rmse_sd": best.cv_rmse_sd,
                         "cv_mae_mean": best.cv_mae_mean, "cv_r2_mean": best.cv_r2_mean}
        oof_cols[fam] = oofs[(fam, int(best.config_id))]
        summary.append({"Model": FAMILY_LABEL[fam], "Search space": spaces[fam], "n_configs": len(g),
                        "Selected": best.description,
                        "CV_RMSE": f"{best.cv_rmse_mean:.3f} $\\pm$ {best.cv_rmse_sd:.3f}",
                        "CV_MAE": best.cv_mae_mean, "CV_R²": best.cv_r2_mean,
                        "Train-fold_RMSE": best.train_rmse_mean,
                        "Conv._warnings (all configs)": int(g.convergence_warnings.sum())})
    summary = pd.DataFrame(summary)
    summary = summary.rename(columns={"CV_R²": "CV_$R^2$"})
    save_table(summary, "q3b_tuning_summary",
               f"Q3b tuning on the training partition ({len(y):,} vehicles; 5 grouped folds by make + "
               "baseModel). Selection: lowest mean held-out fold RMSE. CV columns: mean (and SD) over "
               "the five held-out folds; Train-fold RMSE: mean error on the fitting folds of the same "
               "configuration (gap to CV RMSE = overfitting). Units: MPG. Convergence warnings: summed "
               "over all configurations and folds of the family.",
               raw_cols=["CV_RMSE"], size=r"\scriptsize",
               col_format=r"l>{\raggedright\arraybackslash}p{3.6cm}r>{\raggedright\arraybackslash}p{3.0cm}rrrrr")
    # save_table escapes headers; restore the R^2 math header in the .tex
    tex = config.TABLES / "q3b_tuning_summary.tex"
    tex.write_text(tex.read_text().replace(r"\$R\textasciicircum{}2\$", r"$R^2$"))

    rank = design_rank(X)
    n_tt_train, n_tt_scope = int(X.trans_type.isna().sum()), int(epa.scoped().trans_type.isna().sum())
    prep = pd.DataFrame([
        {"Model": "Dummy (mean)", "Continuous (4)": "median imputation", "Binary (5)": "as is",
         "make, VClass": "one-hot, < 50 rows merged", "Other categoricals (4)": "one-hot",
         "Reference level": "--", "Scaling": "none (ignores X)"},
        {"Model": "OLS", "Continuous (4)": "median imputation", "Binary (5)": "as is",
         "make, VClass": "one-hot, < 50 rows merged", "Other categoricals (4)": "one-hot",
         "Reference level": "first level dropped (full rank)", "Scaling": "all columns standardised"},
        {"Model": "Ridge, Lasso", "Continuous (4)": "median imputation", "Binary (5)": "as is",
         "make, VClass": "one-hot, < 50 rows merged", "Other categoricals (4)": "one-hot",
         "Reference level": "none (symmetric penalty)", "Scaling": "all columns standardised"},
        {"Model": "Decision tree, random forest", "Continuous (4)": "median imputation", "Binary (5)": "as is",
         "make, VClass": "one-hot, < 50 rows merged", "Other categoricals (4)": "one-hot",
         "Reference level": "none", "Scaling": "none (split invariant)"},
    ])
    save_table(prep, "q3b_preprocessing",
               "Q3b preprocessing per model family; every step is fitted on the fitting rows only (inside "
               "each training fold in CV). Unseen make / VClass levels go to the merged `infrequent' "
               "column; unseen levels of fuelType1, drive, trans\\_type and startStop are encoded as all "
               f"zeros. trans\\_type is imputed with the fitting-row mode before encoding ({n_tt_train} missing "
               f"values in training, {n_tt_scope} in the whole scope). "
               "OLS and Ridge / Lasso differ only in the reference level: without it, the OLS design "
               f"matrix with intercept is rank-deficient (rank {rank['none']['rank']} of "
               f"{rank['none']['columns']} columns on the training partition; with the first level dropped: "
               f"rank {rank['first']['rank']} of {rank['first']['columns']}), while the penalty makes Ridge / Lasso well-posed without dropping a level.",
               size=r"\scriptsize",
               col_format=r">{\raggedright\arraybackslash}p{2.0cm}>{\raggedright\arraybackslash}p{1.6cm}l"
                          r">{\raggedright\arraybackslash}p{2.0cm}l>{\raggedright\arraybackslash}p{2.6cm}"
                          r">{\raggedright\arraybackslash}p{2.2cm}")

    pd.DataFrame({"row": np.arange(len(y)), "fold": np.asarray(epa._read_split()["cv_fold"]),
                  "y": y.to_numpy(), **oof_cols}).to_csv(PRED_DIR / "q3_oof.csv", index=False)
    save_json(selected, "q3_selected")
    save_json({"design_rank": rank}, "q3b_summary")
    pd.set_option("display.width", 250, "display.max_colwidth", 70)
    print(summary.to_string(index=False))
    for fam in ("ridge", "lasso", "tree", "rf"):
        g = res[res.family == fam].nsmallest(5, "cv_rmse_mean")
        print(f"\n{fam} top 5:\n", g[["description", "cv_rmse_mean", "cv_rmse_sd", "train_rmse_mean",
                                      "convergence_warnings"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
