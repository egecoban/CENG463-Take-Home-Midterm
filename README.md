# CENG 463 Take-Home Midterm — code, results and report

Student: Ege Çoban (310201074)

Two supervised-learning studies on public data:

* **SUPPORT2** (UCI id 880): classification of in-hospital death (`hospdead`), Questions 1, 2, 4, 5.
* **EPA fuel economy** (fueleconomy.gov `vehicles.csv`): regression of combined MPG (`comb08`), Question 3.

The report is `report/main.pdf` (source `report/main.tex`). Every result in it (metric, table,
figure) comes from a file in `results/` that a script in `scripts/` writes, and study background
comes from the cited literature.

## Repository layout

```
data/raw/            raw files + MANIFEST.json (URL, download time, size, SHA-256)
data/splits/         fixed partitions (created once, verified on every load)
src/                 shared code: config (paths, SEED = 463), loaders, pipelines, models, tables, plots
scripts/             the analysis scripts, q1a_audit.py ... q5e_test.py (order in §3), and run_all.py
results/             JSON records and selections
results/tables/      every report table (.tex) with a CSV copy (.csv; *_full.csv = unrounded)
results/figures/     every report figure (.pdf for the report, .png for viewing)
results/predictions/ out-of-fold, validation and test predictions
report/              LaTeX report: main.tex, sections/, tables/ (hand-kept tables), figures/, references.bib
```

## 1. Setup

Tested on macOS 27.2 (Apple M5, arm64), Python 3.14.10. Other platforms should work but were not
tested; tree ensembles may differ in the last digits across platforms.

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements-lock.txt
```

`requirements.txt` lists the direct dependencies (numpy, pandas, scipy, scikit-learn, matplotlib,
joblib) with pinned versions; `requirements-lock.txt` is the full resolved set used for the reported
run.

The report is built with [Tectonic](https://tectonic-typesetting.github.io) 0.17.0 (it fetches the
LaTeX packages it needs on first use):

```bash
brew install tectonic   # or see the Tectonic website for other platforms
```

## 2. Data

The raw files are part of the repository (about 5 MB). Check them against the manifest:

```bash
.venv/bin/python -m src.download_data --verify
```

Both lines must say `[OK] ... sha256 matches manifest`. If a file is missing,
`.venv/bin/python -m src.download_data` downloads it. The EPA file is updated by its publisher, so a
fresh download can differ from the archived copy; the archived copy in `data/raw/` is the version
behind every reported result.

| File | SHA-256 |
|---|---|
| `data/raw/support2.csv` | `9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de` |
| `data/raw/epa_vehicles.csv.zip` | `5aedc6ba26b38ffbfa7c5995a3c686b51af7151b7becc63e350a4d94ca4e25b4` |

Data sources: SUPPORT2 — UCI Machine Learning Repository (dataset 880); the data were made
available by the Vanderbilt University Department of Biostatistics (Prof. Frank Harrell), study
described by Knaus et al. (1995). EPA — U.S. Department of Energy / U.S. Environmental Protection
Agency, https://www.fueleconomy.gov/feg/download.shtml.

## 3. Running the analysis

All commands run from the repository root. Commit first (or work in a fresh clone): a run rewrites
the tables, figures and predictions in `results/`, and only the pinned files below are protected.

Everything, in order (Q1a → Q5d), or selected steps:

```bash
.venv/bin/python -m scripts.run_all --list      # the steps and which ones would be skipped
.venv/bin/python -m scripts.run_all             # run them
.venv/bin/python -m scripts.run_all --from q4a_tune
.venv/bin/python -m scripts.run_all --only q5b_robustness q5c_bootstrap
```

Run single steps through `run_all --only`, not as `python -m scripts.<step>`: `q2b_tune`,
`q3b_tune`, `q4a_tune` and `q5d_selection` rewrite a pinned selection file, and only the runner
restores it. Never run `q3f_test` or `q5e_test` directly (`q3f_test` has no run-once guard of its
own).

Order (each step reads what the earlier ones wrote):

| Question | Scripts |
|---|---|
| Q1 | `q1a_audit`, `q1b_split`, `q1c_preprocess`, `q1c_leakage_screen`, `q1_timing_audit`, `q1d_leakage_demo`, `q1e_audit_tables` |
| Q2 | `q2b_tune`, `q2c_evaluate`, `q2d_imbalance`, `q2e_errors` |
| Q3 | `q3a_audit`, `q3b_tune`, `q3c_complexity`, `q3d_regularization`, `q3e_evaluate`, `q3f_test` (test) |
| Q4 | `q4a_tune`, `tuning_grids` (Q2b/Q4a search-space table), `q4b_tree`, `q4c_forest`, `q4d_boosting`, `q4e_evaluate` |
| Q5 | `q5a_candidates`, `q5b_robustness`, `q5c_bootstrap`, `q5d_selection`, `q5e_test` (test) |

Randomness: `SEED = 463` (`src/config.py`) for the fixed splits, the cross-validation folds, the
models and the resampling procedures (Q5b / Q5c derive per-copy seeds from it; the validation noise
column of `q4e_evaluate` uses 464). Only the Q1b repetition studies (1,000 random vs stratified
splits) use seeds 0–999 by design; the EPA `GroupKFold` is unshuffled.

### Test partitions are opened once

`q3f_test` (EPA) and `q5e_test` (SUPPORT2) evaluate the frozen models on the held-out test
partitions. Each was run exactly once, after its selection was locked; their records are
`results/q3f_test.json`, `results/q5e_test.json` and the marker `results/q5e_test.opened`.

* `run_all` skips both unless `--include-test` is given, and even then refuses a test script while
  its record exists. In this repository both records exist, so the runner never re-opens a test
  partition or overwrites a test output.
* `q5e_test` also refuses on its own if `results/q5e_test.json` or `results/q5e_test.opened` exists.
* To reproduce a test evaluation independently, clone the repository into a fresh folder and delete
  the records there first (`results/q3f_test.json` for Q3; both `results/q5e_test.json` and
  `results/q5e_test.opened` for Q5), then run `run_all --include-test`. Never do this in the
  submitted copy. Before each test step the runner restores the pinned selections, so the test
  script evaluates exactly the frozen models.

### Locked files

The selections were fixed before the test partitions were opened and are pinned by SHA-256
(report, Appendix, table "Pinned files"):

| File | SHA-256 |
|---|---|
| `data/splits/support2_splits.json` | `89d6959121a3ba27…` |
| `data/splits/epa_splits.json` | `4cefcf286ad66559…` |
| `results/q2_selected.json` | `fea644cf8ba01da3…` |
| `results/q3_selected.json` | `1c6609e64b8ac947…` |
| `results/q4_selected.json` | `700b99675b0c63e9…` |
| `results/q5_selection_rule.json` | `34be2719aef0ba7c…` |
| `results/q3f_test.json` | `957ee05e7c0fbabe…` |
| `results/q5e_test.json` | `17eeedf08cb0934a…` |

`.venv/bin/python -m scripts.run_all --dry-run` compares every file with these pins (the full hashes
are in `scripts/run_all.py` and in the report).

`run_all` refuses to start if a pinned file differs from its pin (restore it with
`git checkout -- <file>`), and checks the raw data against the manifest. Re-running `q2b_tune`,
`q3b_tune`, `q4a_tune` or `q5d_selection` rewrites its selection file (`q5d_selection` also stamps a
creation time, and its cost criterion uses wall-clock timings). After the run (also after a failure
or an interruption) and before any test step, the runner:

* keeps the rerun version as `results/<name>.rerun.json`;
* restores the pinned original;
* reports whether the decision fields are unchanged: hyper-parameters and threshold of each family;
  for the Q5 rule, the selected model, its parameters and threshold, the weights, the rubrics and
  the frozen candidates. All other differing fields are listed in
  `results/run_all_backup/<name>.diff.txt`.

It exits with a non-zero status if a step fails, a pinned input or test record changed, or a
decision field changed.

## 4. Building the report

```bash
cd report && tectonic main.tex
```

The report reads tables from `../results/tables/` and figures from `../results/figures/`, so it picks
up a rerun automatically. The protocol diagram is a separate TikZ file:

```bash
cd report/figures && tectonic protocol.tex
```

`report/tables/` holds three hand-kept tables (traceability of the exam items, computing environment,
pinned files); they are not generated by a script.

## 5. Use of an LLM

LLM assistance (Claude Code) was used under the course rules solely for coding, debugging,
environment setup, visualization and LaTeX formatting, and English grammar proofreading on
student-written sentences. All methodological decisions and scientific interpretations in the report
are the student's own; Section 8 of the report provides the full disclosure.
