"""Snapshot every downstream output before the retrained models overwrite it.

The manuscript quotes dozens of numbers that are not model metrics but are
derived from them: the PRI means and per-component values, the CDS medians and
dimension statistics, the time-split figures, the simvastatin panel, the
reference-drug benchmark. Those are written into the prose by hand, so the only
reliable way to find the ones that moved is to keep the old files and diff.

  python snapshot_outputs.py save     # before rerun_downstream.sh
  python snapshot_outputs.py diff     # after, to list what changed
"""
from __future__ import annotations

import filecmp
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
SNAP = Path(r"D:\tmp\jcamd_pre_retrain_outputs")
APP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")

# Everything the chain rewrites, relative to its own root.
SOURCES = [
    (REV / "revision_analyses", "revision_analyses", (".csv", ".json", ".txt", ".log")),
    (REV / "figures", "figures", (".pdf",)),
    (APP / "admet_x", "platform", (".json",)),
]
# Only this one file is taken from the platform tree.
PLATFORM_ONLY = {"reference_benchmark_results.json"}


def files():
    out = []
    for root, label, exts in SOURCES:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if not p.is_file() or p.suffix not in exts:
                continue
            if "__pycache__" in p.parts:
                continue
            if label == "platform" and p.name not in PLATFORM_ONLY:
                continue
            out.append((p, Path(label) / p.relative_to(root)))
    return out


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "save"

    if mode == "save":
        if SNAP.exists():
            shutil.rmtree(SNAP)
        n = 0
        for src, rel in files():
            dst = SNAP / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            n += 1
        print(f"snapshotted {n} files to {SNAP}")
        return

    if mode == "diff":
        if not SNAP.exists():
            sys.exit(f"no snapshot at {SNAP}; run 'save' before the chain")
        changed, added, gone = [], [], []
        current = {rel: src for src, rel in files()}
        for rel, src in sorted(current.items()):
            old = SNAP / rel
            if not old.exists():
                added.append(rel)
            elif not filecmp.cmp(old, src, shallow=False):
                changed.append(rel)
        for old in sorted(SNAP.rglob("*")):
            if old.is_file() and old.relative_to(SNAP) not in current:
                gone.append(old.relative_to(SNAP))

        print(f"{len(changed)} changed, {len(added)} new, {len(gone)} no longer written\n")
        for label, items in (("CHANGED", changed), ("NEW", added), ("GONE", gone)):
            if items:
                print(label)
                for i in items:
                    print("   ", i)
        print(f"\nOld files kept at {SNAP} for value-by-value comparison.")
        return

    sys.exit("usage: snapshot_outputs.py [save|diff]")


if __name__ == "__main__":
    main()
