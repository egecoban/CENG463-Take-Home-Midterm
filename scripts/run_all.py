"""Run the whole analysis in the documented order (Questions 1-5).

Usage (from the repository root, with the project virtual environment):
    .venv/bin/python -m scripts.run_all                 # Q1a ... Q5d; no test partition is opened
    .venv/bin/python -m scripts.run_all --list          # show the steps and which would be skipped
    .venv/bin/python -m scripts.run_all --dry-run       # --list plus the check of the pinned files
    .venv/bin/python -m scripts.run_all --from q4a_tune # resume at a step
    .venv/bin/python -m scripts.run_all --only q2c_evaluate q2d_imbalance
    .venv/bin/python -m scripts.run_all --include-test  # also the two test scripts (see below)

Before a full run, commit (or work in a fresh clone): a run rewrites the tables, figures and
predictions in results/. Only the pinned files listed below are protected by this runner.

Test partitions. q3f_test (EPA) and q5e_test (SUPPORT2) evaluate on a held-out test partition and are
meant to run exactly once. They are skipped unless --include-test is given, and even then a test
script is refused while its record exists:
    q3f_test  refused if results/q3f_test.json exists
    q5e_test  refused if results/q5e_test.json or results/q5e_test.opened exists
In the submitted repository all three records exist, so this runner never re-opens a test partition
and never overwrites a test output.

Pinned files. The raw data, the two split files, the Q2/Q3/Q4 selections, the Q5 selection rule and
the two test records are pinned by SHA-256 (PINNED below; report, table "Pinned files").
  1. Before the first step every pinned file that exists must match its hash, otherwise the runner
     refuses to start (restore the file from git first). Test records may be absent (independent
     reproduction of a test evaluation in a fresh clone).
  2. The selection files are copied to results/run_all_backup/ (only copies that match the pins).
  3. q2b_tune, q3b_tune, q4a_tune and q5d_selection rewrite their selection file. After the run (also
     after a failure, Ctrl-C, SIGTERM or SIGHUP) and before every test step, a rewritten selection is
     kept as results/<name>.rerun.json, the pinned original is restored, and the runner reports
     whether the *decision fields* are unchanged (per family: hyper-parameters and threshold; for the
     Q5 rule: selected model, its parameters and threshold, weights, rubrics and frozen candidates).
     Other fields (creation time, wall-clock timings and the cost scores derived from them, input
     hashes) vary from run to run and machine to machine; the full list of differing fields is
     written to results/run_all_backup/<name>.diff.txt.
The exit status is non-zero if a step fails, a pinned input or test record changed, or a decision
field changed.

Running a selection-writing script directly (python -m scripts.q5d_selection) bypasses this
protection; use run_all --only <step> instead.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from src import config

ROOT = config.ROOT
RESULTS = config.RESULTS

# Order matters: later steps read the selections and predictions written by earlier ones.
STEPS: list[tuple[str, str]] = [
    ("q1a_audit", "Q1a  SUPPORT2 audit"),
    ("q1b_split", "Q1b  SUPPORT2 60/20/20 split (created once, verified afterwards)"),
    ("q1c_preprocess", "Q1c  preprocessing pipelines"),
    ("q1c_leakage_screen", "Q1c  leakage screen of the main feature set"),
    ("q1_timing_audit", "Q1   timing audit: zero vitals, missingness by source (F-09/F-10/F-12)"),
    ("q1d_leakage_demo", "Q1d  controlled leakage demonstration"),
    ("q1e_audit_tables", "Q1e  audit tables"),
    ("q2b_tune", "Q2b  classifier tuning (writes q2_selected.json)"),
    ("q2c_evaluate", "Q2c  validation evaluation"),
    ("q2d_imbalance", "Q2d  class-imbalance intervention"),
    ("q2e_errors", "Q2e  error analysis"),
    ("q3a_audit", "Q3a  EPA audit and grouped split (created once, verified afterwards)"),
    ("q3b_tune", "Q3b  regressor tuning (writes q3_selected.json)"),
    ("q3c_complexity", "Q3c  complexity curves"),
    ("q3d_regularization", "Q3d  regularisation paths"),
    ("q3e_evaluate", "Q3e  validation evaluation"),
    ("q3f_test", "Q3f  EPA TEST evaluation (run-once)"),
    ("q4a_tune", "Q4a  tree / ensemble tuning (writes q4_selected.json)"),
    ("tuning_grids", "Q2b/Q4a  search spaces of the classifiers (report table)"),
    ("q4b_tree", "Q4b  single tree"),
    ("q4c_forest", "Q4c  random forest"),
    ("q4d_boosting", "Q4d  boosting"),
    ("q4e_evaluate", "Q4e  comparison, cost, importance"),
    ("q5a_candidates", "Q5a  finalised candidates"),
    ("q5b_robustness", "Q5b  robustness to missing measurements"),
    ("q5c_bootstrap", "Q5c  paired bootstrap"),
    ("q5d_selection", "Q5d  multi-criteria selection (writes q5_selection_rule.json)"),
    ("q5e_test", "Q5e  SUPPORT2 TEST evaluation (run-once)"),
]
STEP_NAMES = [name for name, _ in STEPS]

# A test script is refused while any of its records exists.
TEST_RECORDS: dict[str, list[Path]] = {
    "q3f_test": [RESULTS / "q3f_test.json"],
    "q5e_test": [RESULTS / "q5e_test.json", RESULTS / "q5e_test.opened"],
}

# SHA-256 of the submitted files (report, table "Pinned files"; FINDINGS D-66, D-69).
PINNED_INPUTS = {
    config.SUPPORT2_CSV: "9da794bbd5c3a6a816e677cc17535e58c122d9ef4cbefd404489330a9f9cd2de",
    config.EPA_ZIP: "5aedc6ba26b38ffbfa7c5995a3c686b51af7151b7becc63e350a4d94ca4e25b4",
    config.SUPPORT2_SPLITS: "89d6959121a3ba271853bef3ed8bafe0a492fffe22217943af9190a3c8cf6655",
    config.DATA_SPLITS / "epa_splits.json": "4cefcf286ad66559b74a276fba16b86a9017553b8fc9152cc5b1110813273c86",
}
PINNED_SELECTIONS = {  # rewritten by q2b / q3b / q4a / q5d: backed up and restored
    RESULTS / "q2_selected.json": "fea644cf8ba01da3cd14e003b03ffaa07e7b9291ff22395aac5d1d106d73adb0",
    RESULTS / "q3_selected.json": "1c6609e64b8ac947f77daed4212dc9b6f009433bb2c80b97ac15bd7d09b19b72",
    RESULTS / "q4_selected.json": "700b99675b0c63e925cdac9b8ccd411e1bca3056f8c27d5c6db31303b964afaf",
    RESULTS / "q5_selection_rule.json": "34be2719aef0ba7c3bdfe50bb1725a037aecc2583935306948dea81c283b0e8f",
}
PINNED_TEST_RECORDS = {  # may be absent only for an independent test reproduction in a fresh clone
    RESULTS / "q3f_test.json": "957ee05e7c0fbabeed4b63358f4fa0a40384fd2bf4fd6914307cb4b7e99e0aba",
    RESULTS / "q5e_test.json": "17eeedf08cb0934a097f1f00356593819b57158787328d5f49def379a959ee20",
}
Q5_DECISION_FIELDS = ("selected", "selected_params", "selected_threshold", "weights", "rubrics",
                      "candidates_frozen")

BACKUP_DIR = RESULTS / "run_all_backup"


class Terminated(Exception):
    """Raised on SIGTERM / SIGHUP so that the restore in `finally` still runs."""


def _on_signal(signum, _frame):
    raise Terminated(f"signal {signum}")


def sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def diff_paths(a, b, prefix: str = "") -> list[str]:
    """Leaf paths at which two JSON values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b), key=str):
            out += diff_paths(a.get(k), b.get(k), f"{prefix}.{k}" if prefix else str(k))
        return out
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [p for i, (x, y) in enumerate(zip(a, b)) for p in diff_paths(x, y, f"{prefix}[{i}]")]
    return [] if a == b else [prefix or "(root)"]


def decision_view(path: Path, obj: dict) -> dict:
    """The fields of a selection file that constitute the decision."""
    if path.name == "q5_selection_rule.json":
        return {k: obj.get(k) for k in Q5_DECISION_FIELDS}
    return {fam: {k: v.get(k) for k in ("params", "threshold")} if isinstance(v, dict) else v
            for fam, v in obj.items()}


def test_refusal(name: str, include_test: bool) -> str | None:
    """Return the reason a test step must not run, or None if it may run."""
    if name not in TEST_RECORDS:
        return None
    if not include_test:
        return "test script: skipped (pass --include-test to consider it)"
    existing = [rel(p) for p in TEST_RECORDS[name] if p.exists()]
    if existing:
        return "test script: refused, its locked record exists (" + ", ".join(existing) + ")"
    return None


def select_steps(args) -> list[str]:
    if args.only:
        unknown = [s for s in args.only if s not in STEP_NAMES]
        if unknown:
            sys.exit(f"unknown step(s): {', '.join(unknown)}; see --list")
        return [s for s in STEP_NAMES if s in args.only]
    if args.start:
        if args.start not in STEP_NAMES:
            sys.exit(f"unknown step: {args.start}; see --list")
        return STEP_NAMES[STEP_NAMES.index(args.start):]
    return list(STEP_NAMES)


def preflight() -> list[str]:
    """Compare every pinned file with its hash; return the problems (empty list = ready)."""
    problems = []
    print("== pinned files (SHA-256)")
    for path, pin in {**PINNED_INPUTS, **PINNED_SELECTIONS, **PINNED_TEST_RECORDS}.items():
        now = sha256(path)
        if now == pin:
            status = "ok"
        elif now is None and path in PINNED_TEST_RECORDS:
            status = "absent (test not yet run here)"
        else:
            status = "MISSING" if now is None else "DIFFERS from pin"
            problems.append(f"{rel(path)}: {status.lower()}")
        print(f"  {status:<32} {pin[:16]}...  {rel(path)}")
    marker = RESULTS / "q5e_test.opened"
    print(f"  {'present' if marker.exists() else 'absent':<32} {'(marker)':<19}  {rel(marker)}")
    return problems


def verify_raw_data() -> None:
    """Check data/raw against MANIFEST.json (never downloads)."""
    print("\n== verify raw data against data/raw/MANIFEST.json", flush=True)
    subprocess.run([sys.executable, "-m", "src.download_data", "--verify"], cwd=ROOT, check=True)


def backup_selections() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for path, pin in PINNED_SELECTIONS.items():
        backup = BACKUP_DIR / path.name
        if sha256(backup) == pin:
            continue  # an existing good backup is never replaced
        if sha256(path) != pin:  # preflight guarantees this does not happen
            raise RuntimeError(f"refusing to back up {rel(path)}: it does not match its pin")
        shutil.copy2(path, backup)


def restore_selections() -> bool:
    """Restore rewritten selection files; True if every decision field is unchanged."""
    ok = True
    for path, pin in PINNED_SELECTIONS.items():
        try:
            if sha256(path) == pin:
                print(f"  {'unchanged':<10} {rel(path)}")
                continue
            backup = BACKUP_DIR / path.name
            rerun = path.with_name(path.stem + ".rerun.json")
            if path.exists():
                shutil.copy2(path, rerun)
            if sha256(backup) != pin:
                raise RuntimeError(f"backup {rel(backup)} does not match the pin; restore {rel(path)} from git")
            shutil.copy2(backup, path)  # 1. restore first ...
            if sha256(path) != pin:
                raise RuntimeError(f"restore of {rel(path)} failed")
            # 2. ... then compare (the rerun copy may be truncated if a step was interrupted)
            try:
                old, new = json.loads(path.read_text()), json.loads(rerun.read_text())
                changed_all = diff_paths(old, new)
                changed_decision = diff_paths(decision_view(path, old), decision_view(path, new))
            except (OSError, ValueError, AttributeError) as err:
                ok = False
                print(f"  {'UNREADABLE':<10} {rel(path)}  (rerun copy cannot be compared: {err};"
                      " pinned original restored)")
                continue
            diff_file = BACKUP_DIR / f"{path.stem}.diff.txt"
            diff_file.write_text("\n".join(changed_all) + "\n")
            if changed_decision:
                ok = False
                print(f"  {'DECISION CHANGED':<10} {rel(path)}  fields: {', '.join(changed_decision)}"
                      f"  (rerun kept as {rerun.name}; pinned original restored)")
            else:
                print(f"  {'restored':<10} {rel(path)}  (decision unchanged; {len(changed_all)} other"
                      f" field(s) differ, listed in {rel(diff_file)}; rerun kept as {rerun.name})")
        except Exception as err:  # keep going: every other file must still be restored
            ok = False
            print(f"  {'ERROR':<10} {rel(path)}: {err}")
    return ok


def final_check(records_before: dict[Path, str | None]) -> bool:
    print("\n== pinned files after the run")
    clean = restore_selections()
    for path, pin in PINNED_INPUTS.items():
        same = sha256(path) == pin
        clean &= same
        print(f"  {'unchanged' if same else 'CHANGED':<10} {rel(path)}")
    for path, before in records_before.items():
        now = sha256(path)
        if now == before:
            print(f"  {'unchanged' if now else 'absent':<10} {rel(path)}")
        elif before is None:
            print(f"  {'created':<10} {rel(path)}  (new test record, SHA-256 {now[:16]}...)")
        else:
            clean = False
            print(f"  {'CHANGED':<10} {rel(path)}")
    return clean


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--dry-run", action="store_true", help="list the steps and check the pinned files")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps (in pipeline order)")
    group.add_argument("--from", dest="start", metavar="STEP", help="start at this step")
    ap.add_argument("--include-test", action="store_true",
                    help="also consider the test scripts (each refused while its record exists)")
    args = ap.parse_args()

    selected = select_steps(args)
    plan = [(name, test_refusal(name, args.include_test)) for name in selected]
    labels = dict(STEPS)
    if args.list or args.dry_run:
        for name, reason in plan:
            print(f"  {'skip' if reason else 'run ':<4}  {name:<20} {labels[name]}"
                  + (f"   [{reason}]" if reason else ""))
        if args.dry_run:
            print()
            problems = preflight()
            print("\nready" if not problems else "\nthe runner would refuse to start: " + "; ".join(problems))
            return 1 if problems else 0
        return 0

    problems = preflight()
    if problems:
        print("\nRefusing to start: " + "; ".join(problems)
              + ".\nRestore the pinned files (for example git checkout -- <file>) and try again.")
        return 1
    verify_raw_data()
    for stale in RESULTS.glob("*.rerun.json"):
        stale.unlink()
    backup_selections()
    records_before = {p: sha256(p) for p in PINNED_TEST_RECORDS}

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGHUP, _on_signal)
    failed = None
    t_all = time.perf_counter()
    try:
        for name, reason in plan:
            reason = reason or test_refusal(name, args.include_test)  # re-check: state may have changed
            if reason:
                print(f"\n== {name}: {reason}", flush=True)
                continue
            if name in TEST_RECORDS:
                # A test script checks the pinned selections itself: give it the originals.
                print(f"\n== restore pinned selections before {name}")
                if not restore_selections():
                    failed = f"{name} (not started: a selection decision changed in this run)"
                    break
            print(f"\n== {name}: {labels[name]}", flush=True)
            t0 = time.perf_counter()
            result = subprocess.run([sys.executable, "-m", f"scripts.{name}"], cwd=ROOT)
            print(f"-- {name}: exit {result.returncode}, {time.perf_counter() - t0:.0f} s", flush=True)
            if result.returncode != 0:
                failed = name
                break
    except (KeyboardInterrupt, Terminated) as err:
        failed = f"interrupted ({type(err).__name__})"
    finally:
        clean = final_check(records_before)

    print(f"\nTotal {time.perf_counter() - t_all:.0f} s.", end=" ")
    if failed:
        print(f"Stopped: {failed}.")
    elif not clean:
        print("Finished, but a pinned file or a selection decision changed (see above).")
    else:
        print("Finished; pinned inputs, selections and test records match their pins.")
    return 1 if failed or not clean else 0


if __name__ == "__main__":
    sys.exit(main())
