"""Q3f -- one-shot evaluation of the frozen Q3 candidates on the untouched EPA test partition (D-56).

Run once, after Q3 was locked. The six configurations of results/q3_selected.json are checked against
the lock below, refitted on the training partition (exactly the Q3e models) and scored once on the
test partition. Nothing is selected, tuned or changed here; the winner (random forest) was fixed
beforehand by CV RMSE. Validation scores are recomputed and must equal Q3e.

Outputs: results/tables/q3f_test_metrics.{csv,tex}; results/q3f_test.json;
         results/predictions/q3_test.csv
Run:  python -m scripts.q3f_test
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from src import config, epa
from src.regressors import FAMILIES, FAMILY_LABEL, MERGED, MODE_IMPUTED, PLAIN, fit_counting_warnings, \
    make_model, regression_metrics
from src.tables import save_json, save_table

LOCKED_SHA256 = "1c6609e64b8ac947f77daed4212dc9b6f009433bb2c80b97ac15bd7d09b19b72"
LOCKED_PARAMS = {"dummy": {}, "ols": {}, "ridge": {"alpha": 562.341325}, "lasso": {"alpha": 0.01},
                 "tree": {"max_depth": 20, "min_samples_leaf": 20},
                 "rf": {"max_depth": None, "min_samples_leaf": 1, "max_features": 0.33}}
WINNER = "rf"                                       # fixed beforehand by CV RMSE (D-56)
PRED_DIR = config.RESULTS / "predictions"


def main() -> None:
    path = config.RESULTS / "q3_selected.json"
    selected = json.loads(path.read_text())
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    params = {f: selected[f]["params"] for f in FAMILIES}
    if params != LOCKED_PARAMS:
        raise RuntimeError(f"q3_selected.json does not match the Q3 lock: {params}")
    assert min(FAMILIES, key=lambda f: selected[f]["cv_rmse_mean"]) == WINNER

    X, y = epa.load_partition("train")
    V, yv = epa.load_partition("val")
    T, yt, gt = epa.load_partition("test", allow_test=True, with_group=True)   # the one test access of Q3
    q3e = pd.read_csv(config.TABLES / "q3e_metrics_full.csv").set_index("family")
    grid = pd.read_csv(config.TABLES / "q3b_grid_results.csv")

    # unseen category levels in test (label-free); with drop = "first" an unseen level of a
    # non-merged column is encoded as the reference level, so count them explicitly
    unseen = {c: int((~T[c].isin(set(X[c].dropna())) & T[c].notna()).sum()) for c in MERGED + PLAIN + MODE_IMPUTED}

    rows, preds, n_warn = [], {}, 0
    for fam in FAMILIES:
        m, w = fit_counting_warnings(make_model(fam, params[fam]), X, y)
        n_warn += w
        pv, pt = m.predict(V), m.predict(T)
        mv, mt = regression_metrics(yv, pv), regression_metrics(yt, pt)
        # the refitted model must be the Q3e model (same validation scores)
        assert abs(mv["rmse"] - q3e.loc[fam, "val_rmse"]) < 1e-9, (fam, mv["rmse"], q3e.loc[fam, "val_rmse"])
        g = grid[(grid.family == fam) & (grid.config_id == selected[fam]["config_id"])].iloc[0]
        preds[fam] = pt
        rows.append({"family": fam, **{f"cv_{k}_{q}": g[f"cv_{k}_{q}"] for k in ("mae", "rmse", "r2")
                                         for q in ("mean", "sd")},
                     **{f"val_{k}": v for k, v in mv.items()}, **{f"test_{k}": v for k, v in mt.items()}})
    res = pd.DataFrame(rows)
    res.to_csv(config.TABLES / "q3f_test_metrics_full.csv", index=False)

    pm = lambda m, s: f"{m:.3f} $\\pm$ {s:.3f}".replace("-", "$-$")
    num = lambda v: f"{v:.3f}".replace("-", "$-$")
    tab = pd.DataFrame({
        "Model": [FAMILY_LABEL[f] + (" (winner)" if f == WINNER else "") for f in res.family],
        "CV_MAE": [pm(a, b) for a, b in zip(res.cv_mae_mean, res.cv_mae_sd)],
        "CV_RMSE": [pm(a, b) for a, b in zip(res.cv_rmse_mean, res.cv_rmse_sd)],
        "CV_R2": [pm(a, b) for a, b in zip(res.cv_r2_mean, res.cv_r2_sd)],
        "Validation_MAE": [num(v) for v in res.val_mae], "Validation_RMSE": [num(v) for v in res.val_rmse],
        "Validation_R2": [num(v) for v in res.val_r2],
        "Test_MAE": [num(v) for v in res.test_mae], "Test_RMSE": [num(v) for v in res.test_rmse],
        "Test_R2": [num(v) for v in res.test_r2]})
    unseen_txt = ", ".join(f"{c} {n}" for c, n in unseen.items() if n) or "none"
    save_table(tab, "q3f_test_metrics",
               f"Final Q3 evaluation. The six configurations were frozen on the 5 grouped training folds "
               f"(Q3b; q3\\_selected.json, SHA-256 {sha[:12]}\\ldots) and refitted on the {len(y):,} training "
               f"vehicles; validation ({len(yv):,} vehicles, Q3e) and the untouched test partition "
               f"({len(yt):,} vehicles, {gt.nunique()} "
               f"make + baseModel groups), each scored once. MAE and RMSE in MPG; CV: mean $\\pm$ SD over "
               f"folds. The winner was fixed by CV RMSE before the test evaluation. Test vehicles with a "
               f"category level not seen in training: {unseen_txt} (make and VClass go to the "
               f"`infrequent' column).", raw_cols=list(tab.columns[1:]), size=r"\scriptsize",
               col_format="l" + "r" * 9)
    tex = config.TABLES / "q3f_test_metrics.tex"
    tex.write_text(tex.read_text().replace(r"\makecell[b]{CV \\ R2}", r"\makecell[b]{CV \\ $R^2$}")
                   .replace(r"\makecell[b]{Validation \\ R2}", r"\makecell[b]{Validation \\ $R^2$}")
                   .replace(r"\makecell[b]{Test \\ R2}", r"\makecell[b]{Test \\ $R^2$}"))

    pd.DataFrame({"row": np.arange(len(yt)), "y": yt.to_numpy(), **preds}).to_csv(PRED_DIR / "q3_test.csv", index=False)
    summary = {"q3_selected_sha256": sha, "sha256_matches_lock": sha == LOCKED_SHA256,
               "params": params, "winner_by_cv": WINNER, "convergence_warnings": n_warn,
               "n": {"train": len(y), "val": len(yv), "test": len(yt)},
               "test_target": {"mean": float(yt.mean()), "sd": float(yt.std())},
               "unseen_levels_in_test": unseen,
               "metrics": res.set_index("family").to_dict(orient="index")}
    save_json(summary, "q3f_test")
    pd.set_option("display.width", 250)
    print(res.round(3).to_string(index=False))
    print(json.dumps({k: summary[k] for k in ("q3_selected_sha256", "sha256_matches_lock", "unseen_levels_in_test",
                                                "convergence_warnings", "test_target")}, indent=1))


if __name__ == "__main__":
    main()
