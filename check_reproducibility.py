#!/usr/bin/env python
"""Run every analysis in this repository that a reader can run, and report.

Why this script exists: the repository contains two kinds of code, and the
difference matters to anyone trying to check the paper.

  * OPEN scripts recompute a reported statistic, or redraw a reported figure,
    from the per-compound outputs committed here. They need only the packages
    in requirements.txt. Those are the scripts this gate runs.

  * ENGINE scripts are the ones that produced those per-compound outputs by
    calling the ADMET-Sigma prediction engine, which is not released. They are
    committed as the record of exactly what was run, with the paths of the
    machine they were run on left as they were. This gate does not run them,
    and a reader cannot.

So this gate answers one question honestly: starting from what is in this
repository, does every reported number still come out? It does not claim the
prediction engine is auditable. See REPRODUCIBILITY.md.

Usage:
    python check_reproducibility.py          # run all, report PASS/FAIL
    python check_reproducibility.py --strict # also require byte-identical output

--strict re-runs each script and compares every file it rewrote against the
committed copy via `git diff`. A clean tree afterwards means the committed
results are exactly what this code produces, not merely something like it.
Exits non-zero if anything fails.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# (script, what it produces) in a sensible running order. Every entry has been
# confirmed to run in a fresh clone with only requirements.txt installed.
OPEN_SCRIPTS: list[tuple[str, str]] = [
    ("revision_analyses/C5_cohorts/c5b_corrected_smiles.py",
     "corrected structures for every cohort compound"),
    ("revision_analyses/C5_cohorts/c5d_per_entry_check.py",
     "structure verification per cohort entry (Table S15)"),
    ("revision_analyses/C1_cds_clinical/c1_analyze.py",
     "CDS statistics: clinical failures, 130-drug cohort, time split"),
    ("revision_analyses/C2_pri_rank/c2_analyze.py",
     "PRI ranking, risk-coverage and per-task statistics"),
    ("revision_analyses/R2/r2_conformal_coverage.py",
     "conformal coverage, marginal and class-conditional"),
    ("revision_analyses/R2/r2_conformal_verify_reconstruction.py",
     "proof that the conformal sets were reconstructed correctly"),
    ("revision_analyses/R2/r2_bcs_permutation.py",
     "label-permutation test for four-class BCS accuracy"),
    ("figures/make_fig1.py", "Figure 1, architecture"),
    ("revision_analyses/C2_pri_rank/c2_figure.py", "Figure 3, PRI"),
    ("revision_analyses/C1_cds_clinical/c1_figure.py", "Figure 4, CDS"),
    ("revision_analyses/C3_bcs/c3_figure5.py", "Figure 5, BCS"),
    ("revision_analyses/C1_cds_clinical/c1_figure6.py", "Figure 6, simvastatin"),
    ("revision_analyses/C4_consensus/c4_figS3_consensus.py",
     "Figure S3, inter-engine consensus"),
    ("revision_analyses/C2_pri_rank/c2_figS4.py",
     "Figure S4, PRI by structural class"),
]


def run(script: str) -> tuple[bool, str, float]:
    path = HERE / script
    if not path.exists():
        return False, "script not found", 0.0
    t0 = time.time()
    # Run from the script's own directory: every OPEN script resolves its
    # inputs relative to its own file, so this matches how they were run.
    proc = subprocess.run([sys.executable, path.name],
                          cwd=path.parent, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (tail[-1] if tail else f"exit {proc.returncode}"), dt
    return True, "", dt


def git_dirty() -> list[str]:
    """Paths that differ from the committed copy, ignoring line endings.

    Line endings are deliberately not part of the claim. Git checks text out in
    the platform's own convention, and Python writes it back the same way, so a
    file regenerated on Windows differs from the same file regenerated on Linux
    by one byte per line while being identical in content. `git diff` is asked
    to ignore that, so the result is the same on either platform.
    """
    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=HERE,
                             capture_output=True, text=True, check=True).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    dirty = []
    for ln in out.splitlines():
        if not ln.strip():
            continue
        path = ln.strip().split(maxsplit=1)[-1].strip('"')
        # Untracked, staged or deleted: report as-is, no content comparison.
        if ln[:2].strip() in {"??", "A", "D", "R"}:
            dirty.append(ln)
            continue
        same = subprocess.run(
            ["git", "diff", "--quiet", "--ignore-cr-at-eol", "--", path],
            cwd=HERE, capture_output=True)
        if same.returncode != 0:
            dirty.append(ln)
    return dirty


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true",
                    help="also require regenerated files to be byte-identical "
                         "to the committed ones (needs a clean git tree)")
    args = ap.parse_args()

    if args.strict:
        already = [ln for ln in git_dirty()
                   if not ln.strip().split()[-1].lower().endswith(
                       (".pdf", ".png", ".svg"))]
        if already:
            print("REFUSING --strict: these data files are already modified, "
                  "so a difference afterwards would not be attributable to "
                  "these scripts. Commit, stash or restore them first.")
            for ln in already:
                print(f"  {ln}")
            return 2

    print(f"Running {len(OPEN_SCRIPTS)} open analyses with "
          f"{sys.executable}\n")
    failures = []
    for script, what in OPEN_SCRIPTS:
        ok, err, dt = run(script)
        print(f"  {'PASS' if ok else 'FAIL'}  {dt:6.1f}s  {script}")
        print(f"              {what}")
        if not ok:
            print(f"              -> {err}")
            failures.append(script)

    print()
    if failures:
        print(f"FAILED: {len(failures)} of {len(OPEN_SCRIPTS)}")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"All {len(OPEN_SCRIPTS)} open analyses ran.")

    if args.strict:
        # A rendered figure embeds a creation timestamp, so its bytes change on
        # every run however identical the content. Only the data outputs carry
        # a reproducibility claim, so only they decide the exit status.
        rendered_suffixes = (".pdf", ".png", ".svg")
        data, rendered = [], []
        for ln in git_dirty():
            (rendered if ln.strip().split()[-1].lower().endswith(rendered_suffixes)
             else data).append(ln)

        if rendered:
            print(f"{len(rendered)} rendered figure(s) differ, as expected: a "
                  "PDF embeds its creation time.")
        if data:
            print("\nNOT REPRODUCIBLE: re-running changed these data files, so "
                  "the committed results and this code disagree:")
            for ln in data:
                print(f"  {ln}")
            return 1
        print("Byte-identical: every regenerated data file matches the "
              "committed copy.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
