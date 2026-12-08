"""Q1b -- create the fixed split (D-09/D-10) and compare stratified vs ordinary random sampling.

Uses `hospdead` only for class proportions (allowed by D-13: stratification needs it anyway);
`dzgroup` shares are label-free. Nothing here fits a model.

Outputs
  data/splits/support2_splits.json                (created once; later runs verify it)
  results/tables/q1b_split_partitions.{csv,tex}    sizes / class proportions of the actual split
  results/tables/q1b_split_dzgroup.{csv,tex}       disease-group shares per partition
  results/tables/q1b_sampling_comparison.{csv,tex} 1,000 repeated splits, random vs stratified
  results/tables/q1b_cv_fold_comparison.{csv,tex}  5-fold assignment inside train, KFold vs StratifiedKFold
  results/tables/q1b_sample_size.{csv,tex}         deviation vs sample size (when random sampling fails)
  results/figures/q1b_deviation_ecdf.{pdf,png}, q1b_sample_size.{pdf,png}
  results/q1b_summary.json
Run:  python -m scripts.q1b_split
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from src import config, plotting
from src.support2 import TARGET, create_or_verify_split, load_raw
from src.tables import save_json, save_table

N_REPS = 1000            # repeated splits per scheme (seeds 0..999; seed 463 reproduces the fixed split)
SIZES = [200, 500, 1000, 2000, 9105]
N_REPS_SIZE = 500
SCHEMES = ["random", "stratified"]


def two_stage_split(idx, y, seed, stratify):
    s1 = y[idx] if stratify else None
    dev, test = train_test_split(idx, test_size=0.20, stratify=s1, random_state=seed)
    s2 = y[dev] if stratify else None
    train, val = train_test_split(dev, test_size=0.25, stratify=s2, random_state=seed)
    return {"train": train, "val": val, "test": test}


def main() -> None:
    df = load_raw()
    y = df[TARGET].to_numpy()
    dz = df["dzgroup"].to_numpy()
    groups = np.unique(dz)
    n = len(df)
    p_all = y.mean()
    dz_all = np.array([(dz == g).mean() for g in groups])

    # ---- 1. the actual split (created once, verified afterwards) --------------------------
    split = create_or_verify_split()
    parts = {k: np.asarray(split[k]) for k in ("train", "val", "test")}
    assert sum(len(v) for v in parts.values()) == n
    assert len(set(parts["train"]) | set(parts["val"]) | set(parts["test"])) == n
    rows = [{"partition": "all", "n": n, "n_died": int(y.sum()), "pct_died": 100 * p_all,
             "deviation_pp": 0.0}]
    for k, ix in parts.items():
        rows.append({"partition": k, "n": len(ix), "n_died": int(y[ix].sum()),
                     "pct_died": 100 * y[ix].mean(), "deviation_pp": 100 * (y[ix].mean() - p_all)})
    part_tab = pd.DataFrame(rows)
    save_table(part_tab, "q1b_split_partitions",
               "Fixed stratified 60/20/20 split (seed 463): sizes and in-hospital death rate. "
               "Deviation in percentage points from the full-data rate.", digits=3)

    dz_rows = []
    for g, share in zip(groups, dz_all):
        r = {"dzgroup": g, "all_pct": 100 * share}
        for k, ix in parts.items():
            r[f"{k}_pct"] = 100 * (dz[ix] == g).mean()
        dz_rows.append(r)
    dz_tab = pd.DataFrame(dz_rows)
    save_table(dz_tab, "q1b_split_dzgroup",
               "Disease-group shares (\\%) per partition of the fixed split (label-free). "
               "Stratification was on the outcome only.", digits=2)

    # ---- 2. repeated splits: random vs stratified ------------------------------------------
    idx = np.arange(n)
    rec = []
    for seed in range(N_REPS):
        for scheme in SCHEMES:
            sp = two_stage_split(idx, y, seed, scheme == "stratified")
            for k, ix in sp.items():
                dz_dev = np.abs(np.array([(dz[ix] == g).mean() for g in groups]) - dz_all).max()
                rec.append({"seed": seed, "scheme": scheme, "partition": k,
                            "dev_pp": 100 * (y[ix].mean() - p_all), "dz_maxdev_pp": 100 * dz_dev})
    rec = pd.DataFrame(rec)
    rec["absdev_pp"] = rec.dev_pp.abs()

    def summarize(col):
        g = rec.groupby(["scheme", "partition"])[col]
        return pd.DataFrame({"mean": g.mean(), "median": g.median(),
                             "p95": g.quantile(0.95), "max": g.max()}).reset_index()

    cmp_class = summarize("absdev_pp").assign(quantity="class-rate |deviation| (pp)")
    cmp_dz = summarize("dz_maxdev_pp").assign(quantity="max dzgroup-share |deviation| (pp)")
    cmp_tab = pd.concat([cmp_class, cmp_dz], ignore_index=True)
    cmp_tab["partition"] = pd.Categorical(cmp_tab.partition, ["train", "val", "test"])
    cmp_tab["quantity"] = pd.Categorical(cmp_tab.quantity, [cmp_class.quantity[0], cmp_dz.quantity[0]])
    cmp_tab = cmp_tab.sort_values(["quantity", "partition", "scheme"])[
        ["quantity", "partition", "scheme", "mean", "median", "p95", "max"]]
    save_table(cmp_tab, "q1b_sampling_comparison",
               f"Random vs stratified two-stage 60/20/20 splitting over {N_REPS:,} repetitions "
               "(seeds 0--999). Absolute deviation $|\\cdot|$ from the full-data value, in percentage points.",
               digits=3, col_format="lllrrrr")

    # ---- 3. CV folds inside the fixed training partition -----------------------------------
    tr = parts["train"]
    ytr = y[tr]
    p_tr = ytr.mean()
    cv_rec = []
    for seed in range(N_REPS):
        for scheme, cv in (("random KFold", KFold(5, shuffle=True, random_state=seed)),
                           ("StratifiedKFold", StratifiedKFold(5, shuffle=True, random_state=seed))):
            devs = [100 * abs(ytr[held].mean() - p_tr) for _, held in cv.split(tr, ytr)]
            cv_rec.append({"scheme": scheme, "max_fold_absdev_pp": max(devs)})
    cv_rec = pd.DataFrame(cv_rec)
    g = cv_rec.groupby("scheme")["max_fold_absdev_pp"]
    cv_tab = pd.DataFrame({"mean": g.mean(), "p95": g.quantile(0.95), "max": g.max()}).reset_index()
    stored_fold = np.asarray(split["cv_fold"])
    stored_dev = max(100 * abs(ytr[stored_fold == k].mean() - p_tr) for k in range(config.N_CV_FOLDS))
    cv_tab = pd.concat([cv_tab, pd.DataFrame([{"scheme": "stored fixed folds (seed 463)",
                                              "mean": stored_dev, "p95": np.nan, "max": np.nan}])],
                       ignore_index=True)
    save_table(cv_tab, "q1b_cv_fold_comparison",
               f"5-fold assignment inside the training partition (n = {len(tr):,}): largest "
               f"per-fold class-rate $|$deviation$|$ (pp) over {N_REPS:,} repetitions; last row: the "
               "single fold assignment stored with the split.", digits=3)

    # ---- 4. when does random sampling fail? deviation vs sample size -----------------------
    rng_rows = []
    for size in SIZES:
        for seed in range(N_REPS_SIZE):
            rng = np.random.default_rng(seed)
            sub = idx if size == n else rng.choice(idx, size=size, replace=False)
            p_sub = y[sub].mean()
            for scheme in SCHEMES:
                sp = two_stage_split(sub, y, seed, scheme == "stratified")
                rng_rows.append({"n": size, "scheme": scheme, "n_val": len(sp["val"]),
                                 "val_absdev_pp": 100 * abs(y[sp["val"]].mean() - p_sub)})
    ss = pd.DataFrame(rng_rows)
    g = ss.groupby(["n", "scheme"])
    ss_tab = pd.DataFrame({"n_val": g.n_val.first(), "mean": g.val_absdev_pp.mean(),
                           "p95": g.val_absdev_pp.quantile(0.95),
                           "max": g.val_absdev_pp.max()}).reset_index()
    save_table(ss_tab, "q1b_sample_size",
               f"Validation-partition class-rate $|$deviation$|$ (pp) vs total sample size n "
               f"({N_REPS_SIZE} repetitions per n; subsample drawn without replacement).", digits=3)

    # ---- figures ---------------------------------------------------------------------------
    plotting.setup()
    import matplotlib.pyplot as plt
    # ECDF of |deviation| per partition (a histogram would be dominated by the stratified spike)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True, sharex=True)
    for ax, k in zip(axes, ["train", "val", "test"]):
        for i, scheme in enumerate(SCHEMES):
            v = np.sort(rec[(rec.scheme == scheme) & (rec.partition == k)].absdev_pp.to_numpy())
            ax.step(np.r_[0, v], np.r_[0, np.arange(1, len(v) + 1) / len(v)], where="post",
                    color=plotting.SERIES[i], label=scheme)
        ax.set_title(f"{k} (n = {len(parts[k]):,})")
        ax.set_xlabel("|class-rate deviation| (pp)")
    axes[0].set_ylabel(f"share of {N_REPS:,} splits")
    axes[0].legend(loc="lower right")
    plotting.save(fig, "q1b_deviation_ecdf")

    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    for i, scheme in enumerate(SCHEMES):
        d = ss_tab[ss_tab.scheme == scheme]
        ax.plot(d.n, d.p95, marker="o", markersize=5, color=plotting.SERIES[i])
        ax.annotate(scheme, (d.n.iloc[1], d.p95.iloc[1]), textcoords="offset points",
                    xytext=(6, 6 if i == 0 else -12), color=plotting.TEXT, fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(SIZES, [f"{s:,}" for s in SIZES])
    ax.set_xlabel("total sample size n (log scale)")
    ax.set_ylabel("95th pct. |deviation| (pp)")
    ax.set_title("Validation class-rate deviation vs n")
    plotting.save(fig, "q1b_sample_size")

    summary = {
        "full_data_pct_died": 100 * p_all,
        "actual_split": part_tab.to_dict("records"),
        "stored_cv_folds_max_absdev_pp": stored_dev,
        "repeated_split_comparison": cmp_tab.to_dict("records"),
        "cv_fold_comparison": cv_tab.to_dict("records"),
        "sample_size": ss_tab.to_dict("records"),
    }
    save_json(summary, "q1b_summary")

    pd.set_option("display.width", 200)
    for name, t in [("actual split", part_tab), ("dzgroup", dz_tab), ("comparison", cmp_tab),
                    ("cv folds", cv_tab), ("sample size", ss_tab)]:
        print(f"\n== {name}\n", t.round(3).to_string(index=False))
    print(f"\nstored CV folds: max |dev| = {stored_dev:.3f} pp")


if __name__ == "__main__":
    main()
