"""Search spaces of the SUPPORT2 classifiers (Q2b, Q4a) as one report table.

The grids are read from the code that the tuning scripts use (src.classifiers.GRIDS for Q2,
src.trees for Q4), so the table cannot drift from what was searched. As a consistency check, the
number of configurations per model must equal the "Configs" column that q2b_tune and q4a_tune wrote
(results/tables/q2b_tuning_summary.csv, q4a_comparison.csv). The EPA grids are already listed in
q3b_tuning_summary.

Reads no data and fits no model; no pinned or locked file is written.

Outputs: results/tables/tuning_grids.{csv,tex}
Run:  python -m scripts.run_all --only tuning_grids
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config
from src.classifiers import FAMILY_LABEL as Q2_LABEL
from src.classifiers import GRIDS
from src.tables import latex_escape, save_table
from src.trees import (ADA_DEPTHS, ADA_RATES, BASE_GRIDS, BOOST_SELECT_N, GB_DEPTHS, GB_RATES,
                       RF_DEPTHS, RF_LEAVES, RF_MAX_FEATURES, RF_SELECT_N, SELECT_N, TREE_ALPHAS,
                       TREE_DEPTHS, TREE_LEAVES)
from src.trees import FAMILY_LABEL as Q4_LABEL

TIMES = r" $\times$ "
BAGGING = "1.0 (= bagging)"                          # max_features 1.0: all 49 columns


def fmt(v) -> str:
    if v is None:
        return "none"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        if 0 < v < 1e-3 and np.isclose(np.log10(v), round(np.log10(v))):
            return rf"$10^{{{int(round(np.log10(v)))}}}$"   # 1e-09 -> $10^{-9}$
        return f"{v:g}"
    return latex_escape(v)


def axis(name: str, values) -> str:
    return rf"\texttt{{{latex_escape(name)}}} \{{{', '.join(fmt(v) for v in values)}\}}"


def values_of(grid: list[dict], key: str) -> list:
    """Distinct values of one hyper-parameter, in the order they first appear in the grid."""
    out = []
    for p in grid:
        if p[key] not in out:
            out.append(p[key])
    return out


def q2_rows() -> list[dict]:
    lr, knn, cnb, gnb = GRIDS["lr"], GRIDS["knn"], GRIDS["catnb"], GRIDS["gnb"]
    c_values = values_of(lr, "C")
    expected_c = [float(c) for c in np.logspace(-3, 2, 11)]
    assert np.allclose(c_values, expected_c), "C grid changed; update the wording below"
    lr_space = TIMES.join([
        rf"\texttt{{C}}: 11 log-spaced values, $10^{{-3}}$ to $10^{{2}}$",
        axis("class_weight", values_of(lr, "class_weight")),
        axis("imputation", values_of(lr, "imputation")),
        axis("log", values_of(lr, "log"))])
    knn_space = TIMES.join([axis("k", values_of(knn, "k")), axis("weights", values_of(knn, "weights")),
                            axis("imputation", values_of(knn, "imputation")),
                            axis("log", values_of(knn, "log"))])
    cnb_space = TIMES.join([axis("alpha", values_of(cnb, "alpha")), axis("bins", values_of(cnb, "bins"))])
    gnb_space = TIMES.join([axis("var_smoothing", values_of(gnb, "var_smoothing")),
                            axis("log", values_of(gnb, "log"))])
    spaces = {"dummy": "-- (no hyper-parameters)", "lr": lr_space, "knn": knn_space,
              "catnb": cnb_space, "gnb": gnb_space}
    return [{"Study": "Q2", "Model": Q2_LABEL[f], "Search space": spaces[f], "Configs": len(GRIDS[f])}
            for f in ["dummy", "lr", "knn", "catnb", "gnb"]]


def q4_rows() -> list[dict]:
    n_trees = axis("n_estimators", RF_SELECT_N)
    n_rounds = axis("n_estimators", BOOST_SELECT_N)
    spaces = {
        "tree": TIMES.join([axis("criterion", values_of(BASE_GRIDS["tree"], "criterion")), axis("max_depth", TREE_DEPTHS),
                            axis("min_samples_leaf", TREE_LEAVES), axis("ccp_alpha", TREE_ALPHAS)]),
        "rf": TIMES.join([axis("max_depth", RF_DEPTHS), axis("max_features", [BAGGING if v == 1.0 else v for v in RF_MAX_FEATURES]),
                          axis("min_samples_leaf", RF_LEAVES), n_trees]),
        "ada": TIMES.join([r"base-tree " + axis("max_depth", ADA_DEPTHS),
                           axis("learning_rate", ADA_RATES), n_rounds]),
        "gb": TIMES.join([axis("max_depth", GB_DEPTHS), axis("learning_rate", GB_RATES), n_rounds]),
    }
    return [{"Study": "Q4", "Model": Q4_LABEL[f], "Search space": spaces[f],
             "Configs": len(BASE_GRIDS[f]) * len(SELECT_N[f])}
            for f in ["tree", "rf", "ada", "gb"]]


def check_axes() -> None:
    """Every grid key is shown, and each grid is exactly the product of the shown axes, so the
    table cannot omit or invent a searched value."""
    shown = {"lr": ["C", "class_weight", "imputation", "log"], "knn": ["k", "weights", "imputation", "log"],
             "catnb": ["alpha", "bins"], "gnb": ["var_smoothing", "log"],
             "tree": ["criterion", "max_depth", "min_samples_leaf", "ccp_alpha"],
             "rf": ["max_depth", "max_features", "min_samples_leaf"], "ada": ["max_depth", "learning_rate"],
             "gb": ["max_depth", "learning_rate"]}
    constants = {("tree", "max_depth"): TREE_DEPTHS, ("tree", "min_samples_leaf"): TREE_LEAVES,
                 ("tree", "ccp_alpha"): TREE_ALPHAS, ("rf", "max_depth"): RF_DEPTHS,
                 ("rf", "max_features"): RF_MAX_FEATURES, ("rf", "min_samples_leaf"): RF_LEAVES,
                 ("ada", "max_depth"): ADA_DEPTHS, ("ada", "learning_rate"): ADA_RATES,
                 ("gb", "max_depth"): GB_DEPTHS, ("gb", "learning_rate"): GB_RATES}
    for fam, keys in shown.items():
        grid = GRIDS[fam] if fam in GRIDS else BASE_GRIDS[fam]
        assert sorted(grid[0]) == sorted(keys), f"{fam}: grid keys {sorted(grid[0])}, shown {keys}"
        assert int(np.prod([len(values_of(grid, k)) for k in keys])) == len(grid), f"{fam}: not a full product"
        for k in keys:
            if (fam, k) in constants:
                assert values_of(grid, k) == list(constants[(fam, k)]), f"{fam}.{k} differs from its constant"
    assert SELECT_N["rf"] == RF_SELECT_N and SELECT_N["ada"] == SELECT_N["gb"] == BOOST_SELECT_N


def check_counts(df: pd.DataFrame) -> None:
    """The counts must match the tables written by the tuning scripts."""
    written = {}
    for name in ["q2b_tuning_summary", "q4a_comparison"]:
        t = pd.read_csv(config.TABLES / f"{name}.csv")
        for model, n in zip(t["Model"], t["Configs"]):
            n = str(n).replace(",", "")
            if n.isdigit():
                written[model] = int(n)
    for model, n in zip(df["Model"], df["Configs"]):
        assert written.get(model) == n, f"{model}: {n} configurations here, {written.get(model)} in the tuning table"


def main() -> None:
    check_axes()
    df = pd.DataFrame(q2_rows() + q4_rows())
    check_counts(df)
    caption = (r"Search spaces of the SUPPORT2 classifiers (read from the code used for tuning). Every "
               r"configuration is scored on the stored 5 training folds with the pipeline refitted in "
               r"every fold (ensemble sizes are read off one fit per fold at the largest size); selection by OOF Macro-F1 at the configuration's own threshold (0.01 grid), "
               r"tie-break OOF PR-AUC. Configs: selectable configurations; for the ensembles each listed "
               r"\texttt{n\_estimators} value counts separately. \texttt{imputation}: fold median or "
               r"normal-value constants for seven laboratories; \texttt{log}: \texttt{log1p} of the six "
               r"skewed columns. Values beyond the grid borders are "
               r"checked separately (\cref{tab:q2b_edge_check,tab:q4a_edge_check}). EPA grids: "
               r"\cref{tab:q3b_tuning_summary}.")
    save_table(df, "tuning_grids", caption, col_format="llp{0.68\\linewidth}r",
               raw_cols=["Search space"], midrule_after=[4], size=r"\footnotesize")
    print(df[["Study", "Model", "Configs"]].to_string(index=False))


if __name__ == "__main__":
    main()
