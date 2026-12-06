"""Install the retrained models into the platform, after verification.

Order matters here, and an earlier version of this script had it wrong. It
replaced the served checkpoints, deleted the calibrators, and only then tried
to configure Django in order to regenerate them. Besides crashing (``import
django`` does not load ``django.apps``), that sequence meant any failure left
the served directory holding new classifiers and no calibrators, which the
loading path does not detect: it would have served predictions with no
conformal intervals.

So nothing is computed during the swap. Everything, calibrators included, is
produced inside ./staging and checked there; the swap is then a plain copy,
applied to both datasets together, and rolled back from the backup if any part
of it raises.

  python install_models.py            # dry run: prepare, verify, report
  python install_models.py --apply    # install
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STAGE = HERE / "staging"
APP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
MODELS = APP / "admet_x" / "trained_models"
NAMES = ("tox21", "clintox")

# Everything the platform reads. The calibrators are included because they are
# now staged rather than generated in place, and a classifier and its
# calibrator must move as one artefact.
ARTEFACTS = ["metadata.json", "metrics.json", "config.json", "curves.json",
             "training_smiles.txt", "training_fingerprints.npy",
             "training_descriptors.npz", "conformal_calibration.npz",
             "conformal_metadata.json"]
TREES = ["checkpoints", "calibrators"]

# Legacy top-level calibrator_<task>.json files. The loader prefers
# calibrators/ and falls back to these, so stale copies here would be used for
# any task the new calibrators/ directory happens not to cover.
LEGACY_GLOB = "calibrator_*.json"

# Outside the repository: trained_models/* is git-visible and is enumerated by
# loaders, so a sibling backup directory would be both committed and
# potentially picked up as a model.
BACKUP_ROOT = Path(r"D:\tmp\admet_model_backups")


def calibrate_staged(staging_dir: Path) -> int:
    """Fit the conformal calibrators from the staged validation predictions.

    The platform's own function is used, imported by file path: it needs only
    numpy and the standard library at module level, so Django does not have to
    be configured to call it. Doing this in staging means verify_retrain.py can
    check the calibrators before anything is served.
    """
    path = APP / "admet_x" / "services" / "conformal_prediction.py"
    spec = importlib.util.spec_from_file_location("_conformal_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_conformal_mod"] = mod
    spec.loader.exec_module(mod)
    cp = mod.calibrate_from_training(str(staging_dir))
    if cp is None or not cp.calibrators:
        raise RuntimeError(f"calibration produced nothing for {staging_dir}")
    return len(cp.calibrators)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    for name in NAMES:
        if not (STAGE / name / "metadata.json").exists():
            sys.exit(f"{name} is not staged; run retrain_models.py first")

    # --- prepare the staged set -----------------------------------------
    # These two cannot be written correctly by the training run itself: the AD
    # matrix needs the platform's own descriptor names and npz key, and
    # config.json must be read back off the fitted estimators. They write only
    # inside ./staging, so they run in a dry run too, otherwise verification
    # would have nothing correct to check.
    for script, why in (("build_ad_artefacts.py", "AD artefacts to the loader's schema"),
                        ("stamp_hyperparameters.py", "config.json from the fitted estimators")):
        print(f"== {why} ==")
        r = subprocess.run([sys.executable, str(HERE / script), "--apply"],
                           capture_output=True, text=True)
        print(r.stdout[-1200:] or r.stderr[-800:])
        if r.returncode != 0:
            sys.exit(f"{script} failed; nothing installed")

    print("== fitting conformal calibrators in staging ==")
    for name in NAMES:
        try:
            n = calibrate_staged(STAGE / name)
        except Exception as exc:                      # noqa: BLE001
            sys.exit(f"calibration failed for {name}: {exc}")
        print(f"  {name}: {n} calibrators")

    print("== verifying staged artefacts ==")
    r = subprocess.run([sys.executable, str(HERE / "verify_retrain.py")],
                       capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if "FAIL" in l or "RESULT" in l]
    print("\n".join(tail) or r.stdout[-1500:] or r.stderr[-800:])
    if r.returncode != 0:
        sys.exit("verification failed; nothing installed")

    # --- report the change ----------------------------------------------
    for name in NAMES:
        old = json.load(open(MODELS / name / "metadata.json", encoding="utf-8"))
        new = json.load(open(STAGE / name / "metadata.json", encoding="utf-8"))
        print(f"\n== {name} ==")
        print(f"  mean AUC {old['auc_roc']:.4f} -> {new['auc_roc']:.4f}")
        for t in new["tasks"]:
            o = old.get("per_task_metrics", {}).get("auc_roc", {}).get(t)
            n_ = new["per_task_metrics"]["auc_roc"][t]
            if o is not None:
                print(f"    {t:16} {o:.3f} -> {n_:.3f}  ({n_ - o:+.3f})")
        ot, nt = old.get("optimal_thresholds", {}), new["optimal_thresholds"]
        moved = [t for t in nt if t in ot and abs(ot[t] - nt[t]) > 0.005]
        print(f"  thresholds changed for {len(moved)}/{len(nt)} tasks")

    if not a.apply:
        print("\ndry run only; pass --apply to install")
        return

    # --- atomic-ish swap -------------------------------------------------
    stamp = time.strftime("%Y%m%d_%H%M%S")
    backups = {}
    for name in NAMES:
        b = BACKUP_ROOT / stamp / name
        b.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(MODELS / name, b)
        backups[name] = b
        print(f"  backed up {name} to {b}")

    try:
        for name in NAMES:
            src, dst = STAGE / name, MODELS / name
            for tree in TREES:
                if (dst / tree).exists():
                    shutil.rmtree(dst / tree)
                if (src / tree).exists():
                    shutil.copytree(src / tree, dst / tree)
            for f in ARTEFACTS:
                if (src / f).exists():
                    shutil.copy(src / f, dst / f)
            for p in list(dst.glob(LEGACY_GLOB)):
                p.unlink()
            expected = set(ARTEFACTS) | set(TREES)
            leftover = [p.name for p in dst.iterdir() if p.name not in expected]
            print(f"  {name}: installed"
                  + (f"; NOT replaced by this run: {leftover}" if leftover else ""))
    except Exception as exc:                          # noqa: BLE001
        print(f"\nINSTALL FAILED: {exc}\n  restoring from backup")
        for name, b in backups.items():
            dst = MODELS / name
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(b, dst)
            print(f"    restored {name}")
        sys.exit("rolled back; the served models are unchanged")

    print(f"\ninstalled. Backups: {BACKUP_ROOT / stamp}")
    print("Next: manage.py verify_toxicity_models, then rerun_downstream.sh")


if __name__ == "__main__":
    main()
