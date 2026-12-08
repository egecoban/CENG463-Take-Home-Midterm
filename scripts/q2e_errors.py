"""Q2e -- error analysis of the finalized Q2 candidate on validation (D-39, D-40).

Finalized candidate: the Q2 model with the best validation Macro-F1 at its frozen threshold
(tie-break PR-AUC), read from q2c_validation_full.csv. No test data are read.

Error analysis method (D-40):
(A) the candidate is logistic regression, so its logit decomposes exactly into per-feature
contributions beta_j * (z_j - mean_j), z = transformed input, mean over the training partition
(= linear SHAP with the training partition as background). Contributions are summed within eight
input groups; a false positive is attributed to the group that raised its risk most, a false
negative to the group that lowered it most.
(explained share) main driver's contribution / sum of all group contributions towards the wrong
class, so that errors with mixed causes are visible.
(D) model-independent check: FN vs TP and FP vs TN profiles of the raw validation inputs (medians,
standardised mean differences, missing-data and disease-group shares).
Length of stay (slos) is a post-day-3 variable: used only to describe errors, never a feature.

Outputs: results/tables/q2e_error_cases.{csv,tex}, q2e_error_rates.{csv,tex},
         q2e_error_drivers.{csv,tex}, q2e_error_profiles.{csv,tex}, q2e_reference_sensitivity.{csv,tex};
         results/figures/q2e_probability_by_class.{pdf,png};
         results/q2e_summary.json
Run:  python -m scripts.q2e_errors
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src import config, plotting
from src.classifiers import FAMILY_LABEL, make_model
from src.support2 import BINARY_NUMERIC, LABS, VITALS, load_partition
from src.tables import save_json, save_table

N_CASES = 10
SHORT = {"ADL availability / score": "ADL", "disease group / cancer": "disease group",
         "coma score": "coma score", "lab values": "lab values", "lab not measured": "lab not measured",
         "vital signs": "vital signs", "age / comorbidity / hday": "age / comorb. / hday",
         "sex / race": "sex / race"}
GROUP_ORDER = ["ADL availability / score", "disease group / cancer", "coma score", "lab values",
               "lab not measured", "vital signs", "age / comorbidity / hday", "sex / race"]


def feature_group(name: str) -> str:
    if name in ("adlp", "missing_adlp"):
        return "ADL availability / score"
    if name.startswith(("dzgroup_", "ca_")):
        return "disease group / cancer"
    if name == "scoma":
        return "coma score"
    if name in ("meanbp", "hrt", "resp", "temp"):
        return "vital signs"
    if name.startswith("missing_"):
        return "lab not measured"
    if name in ("age", "num.co", "diabetes", "dementia", "hday"):
        return "age / comorbidity / hday"
    if name.startswith(("sex_", "race_")):
        return "sex / race"
    return "lab values"


def feature_label(name: str, row: pd.Series) -> str:
    """Readable 'feature = raw value' for one transformed feature of one patient."""
    if name.startswith("missing_"):                    # indicator: say whether it was recorded
        col = name[8:]
        shown = "ADL" if col == "adlp" else col
        return f"{shown} not recorded" if pd.isna(row[col]) else f"{shown} recorded"
    for cat in ("dzgroup", "ca", "sex", "race"):
        if name.startswith(cat + "_"):
            level, actual = name[len(cat) + 1:], row[cat]
            if pd.isna(actual):
                return f"{cat} missing (imputed as {level})"
            return f"{cat} = {level}" if actual == level else f"{cat} = {actual} (not {level})"
    v = row[name]
    return f"{name} = " + ("missing" if pd.isna(v) else f"{v:.3g}")


PROFILE_ROWS = [  # (section, label, kind, column or level); kind: num = median/SMD, share = % / SMD
    ("missing", "ADL not recorded (%)", "share", ("adlp", "isna")),
    ("missing", "labs missing (of 9)", "num", "labs_missing"),
    ("disease", "CHF (%)", "share", ("dzgroup", "CHF")),
    ("disease", "COPD (%)", "share", ("dzgroup", "COPD")),
    ("disease", "Colon Cancer (%)", "share", ("dzgroup", "Colon Cancer")),
    ("disease", "Lung Cancer (%)", "share", ("dzgroup", "Lung Cancer")),
    ("disease", "Cirrhosis (%)", "share", ("dzgroup", "Cirrhosis")),
    ("disease", "ARF/MOSF w/Sepsis (%)", "share", ("dzgroup", "ARF/MOSF w/Sepsis")),
    ("disease", "MOSF w/Malig (%)", "share", ("dzgroup", "MOSF w/Malig")),
    ("disease", "Coma (%)", "share", ("dzgroup", "Coma")),
    ("disease", "metastatic cancer (%)", "share", ("ca", "metastatic")),
    ("coma_vitals", "coma score (scoma)", "num", "scoma"),
    *[("coma_vitals", v, "num", v) for v in VITALS + ["temp"]],
    *[("labs", v, "num", v) for v in LABS + ["sod"]],
    ("baseline", "age", "num", "age"), ("baseline", "num.co", "num", "num.co"),
    ("baseline", "hday", "num", "hday"),
    *[("baseline", f"{b} (%)", "share", (b, 1.0)) for b in BINARY_NUMERIC],
]


def profile_breaks() -> list[int]:
    sec = [s for s, *_ in PROFILE_ROWS]
    return [i for i in range(len(sec) - 1) if sec[i] != sec[i + 1]]


def smd(a: pd.Series, b: pd.Series, share: bool) -> float:
    """Standardised mean difference a - b (observed values only)."""
    a, b = a.dropna().astype(float), b.dropna().astype(float)
    if share:
        pa, pb = a.mean(), b.mean()
        sd = np.sqrt((pa * (1 - pa) + pb * (1 - pb)) / 2)
        return (pa - pb) / sd if sd > 0 else np.nan
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (a.mean() - b.mean()) / sd if sd > 0 else np.nan


def profiles(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, label, kind, spec in PROFILE_ROWS:
        if kind == "share":
            col, level = spec
            v = d[col].isna().astype(float) if level == "isna" else \
                (d[col] == level).astype(float).where(d[col].notna())
        else:
            v = d[spec].astype(float)
        g = {k: v[d.kind == k] for k in ["TP", "FN", "TN", "FP"]}
        stat = (lambda x: 100 * x.mean()) if kind == "share" else (lambda x: x.median())
        rows.append({"Input": label, "TP": stat(g["TP"]), "FN": stat(g["FN"]),
                     "SMD_FN vs TP": smd(g["FN"], g["TP"], kind == "share"),
                     "TN": stat(g["TN"]), "FP": stat(g["FP"]),
                     "SMD_FP vs TN": smd(g["FP"], g["TN"], kind == "share")})
    return pd.DataFrame(rows)


def finalized_family() -> str:
    res = pd.read_csv(config.TABLES / "q2c_validation_full.csv")
    cand = res[(res.threshold_kind == "tuned") & (res.family != "dummy")]
    return cand.sort_values(["macro_f1", "pr_auc"], ascending=False).family.iloc[0]


def rates(d: pd.DataFrame, by: pd.Series, label: str, class_rates: bool = True) -> pd.DataFrame:
    """Error rates per level; FNR / FPR omitted (NaN) when every prediction in a level is the same
    class by construction (predicted-risk bands)."""
    rows = []
    for level, g in d.groupby(by, observed=True, sort=True):
        pos, neg = g.y == 1, g.y == 0
        rows.append({"Grouping": label, "Level": str(level), "n": len(g), "Death rate": g.y.mean(),
                     "Error rate": (g.y != g.pred).mean(),
                     "FNR_(missed deaths)": (g.pred[pos] == 0).mean() if pos.any() and class_rates else np.nan,
                     "FPR_(false alarms)": (g.pred[neg] == 1).mean() if neg.any() and class_rates else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    fam = finalized_family()
    if fam != "lr":
        raise RuntimeError(f"finalized candidate is {fam}; the contribution analysis assumes LR")
    sel = json.loads((config.RESULTS / "q2_selected.json").read_text())[fam]
    X, y = load_partition("train")
    V, yv = load_partition("val")
    slos = load_partition("val", columns=["slos"])[0].slos.to_numpy()   # descriptive only
    model = make_model(fam, sel["params"]).fit(X, y)
    t = sel["threshold"]
    p = model.predict_proba(V)[:, 1]

    pre, lr = model.named_steps["pre"], model.named_steps["clf"]
    names = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    groups = np.array([feature_group(n) for n in names])
    contrib = (pre.transform(V) - pre.transform(X).mean(axis=0)) * lr.coef_[0]
    # exactness check: contributions + logit of the training-mean input = model logit
    logit = np.log(p / (1 - p))
    base = lr.intercept_[0] + pre.transform(X).mean(axis=0) @ lr.coef_[0]
    assert np.allclose(contrib.sum(1) + base, logit, atol=1e-8)
    cg = pd.DataFrame({g: contrib[:, groups == g].sum(1) for g in GROUP_ORDER})

    d = V.reset_index(drop=True).copy()
    d["y"], d["p"], d["pred"], d["slos"] = yv.to_numpy(), p, (p >= t).astype(int), slos
    d["labs_missing"] = V[LABS].isna().sum(axis=1).to_numpy()
    d["kind"] = np.select([(d.y == 1) & (d.pred == 1), (d.y == 0) & (d.pred == 0), (d.y == 0) & (d.pred == 1)],
                          ["TP", "TN", "FP"], "FN")
    d["driver"] = np.where(d.pred == 1, cg.idxmax(axis=1), cg.idxmin(axis=1))
    d["driver_value"] = np.where(d.pred == 1, cg.max(axis=1), cg.min(axis=1))
    # explained share: main driver / total push towards the wrong class (errors only; NaN otherwise)
    push = np.where(d.pred == 1, cg.clip(lower=0).sum(axis=1), (-cg).clip(lower=0).sum(axis=1))
    d["share"] = np.where(d.y != d.pred, np.abs(d.driver_value) / push, np.nan)
    # Reference-point asymmetry: the average training patient is already below the threshold, so a
    # death must be pushed up by `gap` to be detected. An FN whose total upward push is < gap would be
    # missed even without any downward push: its "driver" is then not necessary for the error.
    gap = float(np.log(t / (1 - t)) - base)
    d["net_push"] = cg.sum(axis=1).to_numpy()
    d["up_push"] = cg.clip(lower=0).sum(axis=1).to_numpy()
    d["fn_insufficient"] = (d.y == 1) & (d.pred == 0) & (d.up_push < gap)
    top = np.where(d.pred == 1, contrib.argmax(axis=1), contrib.argmin(axis=1))
    d["top_feature"] = [feature_label(names[j], V.iloc[i]) for i, j in enumerate(top)]

    # ---- the 10 most confident false positives and false negatives -------------------------
    fp = d[d.kind == "FP"].sort_values("p", ascending=False).head(N_CASES)
    fn = d[d.kind == "FN"].sort_values("p").head(N_CASES)
    cases = pd.concat([fp, fn])
    fmt = lambda v, k=1: "--" if pd.isna(v) else f"{v:.{k}f}"
    tab = pd.DataFrame({
        "Error": cases.kind.values, "P(death)": cases.p.values,
        "Disease group": cases.dzgroup.values, "Age": cases.age.round(0).astype(int).values,
        "Coma_score": cases.scoma.astype(int).values, "Mean_BP": [fmt(v, 0) for v in cases.meanbp],
        "PaO2/FiO2": [fmt(v, 0) for v in cases.pafi], "Creat.": [fmt(v) for v in cases.crea],
        "ADL_(patient)": [fmt(v, 0) if not pd.isna(v) else "not rec."
                                                                    for v in cases.adlp],
        "Main driver_(input group)": cases.driver.map(SHORT).values, "Share": cases.share.values,
        "Top single_feature": cases.top_feature.values,
        "Stay_(days)*": cases.slos.astype(int).values})
    save_table(tab, "q2e_error_cases",
               f"The {N_CASES} most confident false positives (survivors with the highest predicted "
               f"risk) and false negatives (deaths with the lowest predicted risk) of the finalized "
               f"candidate ({FAMILY_LABEL[fam].lower()}, threshold {t:.2f}) on validation. Main "
               "driver: the input group whose contribution to the logit (relative to the average "
               "training patient) pushed most towards the wrong class; share: its part of the total push "
               "towards the wrong class; top single feature: the same for one feature (raw value). *Length of stay is recorded after day 3: shown only to interpret the errors, "
               "never used by any model.", digits=2, size=r"\scriptsize", midrule_after=[N_CASES - 1],
               col_format="lrlrrrrrrlrlr")

    # ---- aggregate error rates ---------------------------------------------------------------
    order = d.groupby("dzgroup").y.mean().sort_values().index
    band_edges = sorted({0.0, 0.1, 0.2, t, 0.6, 0.8, 1.0001})        # threshold is always an edge
    band_labels = [f"{a:.2f}--{min(b, 1.0):.2f}" for a, b in zip(band_edges[:-1], band_edges[1:])]
    agg = pd.concat([
        rates(d, pd.Categorical(d.dzgroup, categories=order, ordered=True), "Disease group"),
        rates(d, d.adlp.isna().map({True: "not recorded", False: "recorded"}), "ADL (patient) at day 3"),
        rates(d, pd.cut(d.labs_missing, [-1, 0, 2, 5, 9], labels=["0", "1--2", "3--5", "6--9"]),
              "Labs missing (of 9)"),
        rates(d, pd.cut(d.p, band_edges, right=False, labels=band_labels), "Predicted risk band",
              class_rates=False)],
        ignore_index=True)
    breaks = list(np.cumsum(agg.groupby("Grouping", sort=False).size().to_numpy())[:-1] - 1)
    save_table(agg, "q2e_error_rates",
               f"Validation error rates of the finalized candidate by input characteristics "
               f"(threshold {t:.2f}). FNR: share of deaths predicted as survivors; FPR: share of "
               "survivors predicted as deaths (not defined per predicted-risk band, where all predictions "
               "are one class). Disease groups ordered by death rate.",
               digits=3, size=r"\scriptsize", midrule_after=breaks,
               col_format=r"l>{\raggedright\arraybackslash}p{3.0cm}rrrrr")

    # ---- error drivers over all errors ------------------------------------------------------
    drv = pd.DataFrame({
        "Input group": GROUP_ORDER,
        "FP_main driver (n)": [int(((d.kind == "FP") & (d.driver == g)).sum()) for g in GROUP_ORDER],
        "FN_main driver (n)": [int(((d.kind == "FN") & (d.driver == g)).sum()) for g in GROUP_ORDER],
        "FP_median share": [d.share[(d.kind == "FP") & (d.driver == g)].median() for g in GROUP_ORDER],
        "FN_median share": [d.share[(d.kind == "FN") & (d.driver == g)].median() for g in GROUP_ORDER],
        **{f"Mean_{k}": [cg.loc[(d.kind == k).to_numpy(), g].mean() for g in GROUP_ORDER]
           for k in ["TP", "FN", "FP", "TN"]}})
    save_table(drv, "q2e_error_drivers",
               f"Error drivers over all validation errors ({int((d.kind == 'FP').sum())} false positives, "
               f"{int((d.kind == 'FN').sum())} false negatives). Main driver: input group with the largest "
               "contribution towards the wrong class; median share: its median part of the total push towards "
               "the wrong class (1 = the only group pushing that way). The reference (average training "
               "patient) already lies below the threshold, so for false negatives the downward push is "
               "often not necessary for the error (count in the text). Mean TP / FN / FP / TN: average change of the logit "
               "caused by the group, relative to the average training patient (positive = higher "
               "predicted risk), for true positives, false negatives, false positives and true "
               "negatives.",
               digits=2, size=r"\scriptsize")

    # ---- sensitivity of the attribution to its reference patient (limitation of A) -----------
    Zt, Zv = pre.transform(X), pre.transform(V)
    ytr = y.to_numpy()
    sens = []
    for ref_name, ref in [("training mean (used)", Zt.mean(axis=0)), ("training median", np.median(Zt, axis=0)),
                          ("mean survivor (train)", Zt[ytr == 0].mean(axis=0))]:
        C = (Zv - ref) * lr.coef_[0]
        G = pd.DataFrame({g: C[:, groups == g].sum(1) for g in GROUP_ORDER})
        b0 = lr.intercept_[0] + ref @ lr.coef_[0]
        is_fn, is_fp = (d.kind == "FN").to_numpy(), (d.kind == "FP").to_numpy()
        insuff = is_fn & (G.clip(lower=0).sum(axis=1).to_numpy() < np.log(t / (1 - t)) - b0)
        fn_drv = G.idxmin(axis=1)[is_fn & ~insuff].value_counts()
        fp_drv = G.idxmax(axis=1)[is_fp].value_counts()
        sens.append({"Reference patient": ref_name, "P(death)_of reference": 1 / (1 + np.exp(-b0)),
                     "FN_insufficient push (n)": int(insuff.sum()),
                     "FN top driver_(others)": f"{SHORT[fn_drv.index[0]]} ({fn_drv.iloc[0]})",
                     "FP top driver": f"{SHORT[fp_drv.index[0]]} ({fp_drv.iloc[0]})"})
    sens = pd.DataFrame(sens)
    save_table(sens, "q2e_reference_sensitivity",
               f"Sensitivity of the error attribution to its reference patient ({int(is_fn.sum())} false "
               f"negatives, {int(is_fp.sum())} false positives). FN insufficient push: deaths that would be "
               "missed even without any group pushing towards survival (upward push below the gap "
               "between the reference and the threshold). The counts and drivers shift with the "
               "reference, so the attribution is read together with the reference-free profiles.",
               digits=3, size=r"\small", col_format="lrrll")

    prof = profiles(d)
    save_table(prof, "q2e_error_profiles",
               "Model-independent check of the error patterns: raw validation inputs of missed deaths "
               "(FN) vs detected deaths (TP), and of false alarms (FP) vs correctly predicted survivors "
               "(TN). Numeric rows: median of the observed values and standardised mean difference "
               "(SMD, pooled SD); rows marked (\\%): share of patients and SMD for proportions. "
               "Conventional reading of $|$SMD$|$: 0.2 small, 0.5 medium, 0.8 large. Sex and race are omitted (sensitive "
               "attributes; their contribution to the model is $\\approx$ 0, see the error-driver table).",
               digits=2, size=r"\scriptsize", midrule_after=profile_breaks(),
               col_format="lrrrrrr")

    # ---- summary (incl. descriptive length of stay) -----------------------------------------
    summary = {"finalized_family": fam, "threshold": t, "params": sel["params"],
               "counts": d.kind.value_counts().to_dict(),
               "share_ge_0.5": {k: float((d.share[d.kind == k] >= 0.5).mean()) for k in ["FP", "FN"]},
               "share_median": {k: float(d.share[d.kind == k].median()) for k in ["FP", "FN"]},
               "fn_by_probability_band": {"p < 0.10": int(((d.kind == "FN") & (d.p < 0.1)).sum()),
                                          "0.10 <= p < 0.20": int(((d.kind == "FN") & (d.p >= 0.1) & (d.p < 0.2)).sum()),
                                          f"0.20 <= p < {t:.2f}": int(((d.kind == "FN") & (d.p >= 0.2)).sum())},
               "baseline_logit": float(base), "threshold_logit": float(np.log(t / (1 - t))), "gap": gap,
               "baseline_probability": float(1 / (1 + np.exp(-base))),
               "fn_net_push_positive": int(((d.kind == "FN") & (d.net_push > 0)).sum()),
               "fn_insufficient_upward_push": int(d.fn_insufficient.sum()),
               "fp_net_push_below_gap": int(((d.kind == "FP") & (d.net_push < gap)).sum()),
               "adlp_not_recorded_share": d.groupby("kind").adlp.apply(lambda s: s.isna().mean()).to_dict(),
               "slos_median_by_kind": d.groupby("kind").slos.median().to_dict(),
               "slos_iqr_by_kind": d.groupby("kind").slos.quantile([0.25, 0.75]).unstack().to_dict("index"),
               "coef_top": dict(sorted(zip(names, lr.coef_[0].round(3)), key=lambda kv: -abs(kv[1]))[:10])}
    save_json(summary, "q2e_summary")
    figure(d, t)
    pd.set_option("display.width", 250)
    print(tab.to_string(index=False)); print(agg.round(3).to_string(index=False))
    print(drv.round(2).to_string(index=False)); print(prof.round(2).to_string(index=False))
    print(json.dumps(summary, indent=1, default=str))


def figure(d: pd.DataFrame, t: float) -> None:
    plotting.setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    bins = np.linspace(0, 1, 41)
    for i, (cls, lab) in enumerate([(0, "survived"), (1, "died")]):
        ax.hist(d.p[d.y == cls], bins=bins, histtype="step", lw=2, color=plotting.SERIES[i],
                label=f"{lab} (n = {(d.y == cls).sum():,})")
    ax.axvline(t, color=plotting.TEXT, lw=1, ls="--")
    ymax = ax.get_ylim()[1]
    ax.text(t + 0.01, ymax * 0.93, f"threshold {t:.2f}", fontsize=8, color=plotting.TEXT)
    ax.text(t - 0.01, ymax * 0.75, "deaths left of the line\n= false negatives", ha="right", fontsize=7.5,
            color=plotting.TEXT_2)
    ax.text(t + 0.01, ymax * 0.75, "survivors right of the line\n= false positives", ha="left", fontsize=7.5,
            color=plotting.TEXT_2)
    ax.set(xlabel="predicted probability of in-hospital death (validation)", ylabel="patients", xlim=(0, 1))
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.62))
    fig.tight_layout()
    plotting.save(fig, "q2e_probability_by_class")


if __name__ == "__main__":
    main()
