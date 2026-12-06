"""Gate before installing retrained models: do the artefacts describe themselves?

This is the check the previous deposit failed. For each dataset it reloads the
staged checkpoints, re-scores the held-out test split, and requires the
recomputed AUCs to match metadata.json and metrics.json exactly. It also
confirms the artefact set is complete and internally consistent.

Exits non-zero if anything fails; install_models.py refuses to run until it
passes.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib  # reads only the staged files written by retrain_models.py
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.metrics import roc_auc_score

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
# STAGE holds the artefacts to verify. The checkpoints are too large for this
# repository (~725 MB) and are deposited on Zenodo instead
# (https://doi.org/10.5281/zenodo.18817766). Unpack the deposit and either place
# it at retrain/staging/ or point ADMETS_STAGING at it.
STAGE = Path(os.environ.get("ADMETS_STAGING", HERE / "staging"))
# Where DeepChem caches the MoleculeNet downloads and the scaffold split.
# Any writable directory will do; it is populated on first run.
DC_DIR = Path(os.environ.get("ADMETS_DC_DIR", HERE.parent / ".deepchem_cache"))
TOL = 1e-9

ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok = ok and bool(cond)


def featurize(ids):
    X, keep = [], []
    for i, smi in enumerate(ids):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        X.append(np.array(AllChem.GetMorganFingerprintAsBitVect(m, radius=2, nBits=2048),
                          dtype=np.uint8))
        keep.append(i)
    return np.vstack(X), np.array(keep)


def main():
    import deepchem as dc
    for name in ("tox21", "clintox"):
        d = STAGE / name
        print(f"\n== {name} ==")
        for f in ("metadata.json", "metrics.json", "config.json", "curves.json",
                  "training_smiles.txt", "training_fingerprints.npy",
                  "training_descriptors.npz", "conformal_calibration.npz"):
            check((d / f).exists(), f"{f} present")

        meta = json.load(open(d / "metadata.json", encoding="utf-8"))
        metrics = json.load(open(d / "metrics.json", encoding="utf-8"))
        tasks = meta["tasks"]
        check(len(tasks) == meta["n_tasks"], f"{len(tasks)} tasks")
        for t in tasks:
            check((d / "checkpoints" / f"{t}_rf.joblib").exists()
                  and (d / "checkpoints" / f"{t}_gb.joblib").exists(),
                  f"checkpoints for {t}")
            check(t in meta["optimal_thresholds"], f"threshold for {t}")

        loader = {"tox21": dc.molnet.load_tox21, "clintox": dc.molnet.load_clintox}[name]
        dd = DC_DIR / f"dc_{name}"
        all_tasks, (tr, va, te), _ = loader(featurizer="ECFP", splitter="scaffold",
                                            transformers=[], data_dir=str(dd),
                                            save_dir=str(dd / "save"), reload=True)
        all_tasks = list(all_tasks)
        Xte, k = featurize(te.ids)
        check(len(Xte) == meta["test_size"], f"test size {len(Xte)} == recorded")

        drift = []
        for t in tasks:
            i = all_tasks.index(t)
            rf = joblib.load(d / "checkpoints" / f"{t}_rf.joblib")
            gb = joblib.load(d / "checkpoints" / f"{t}_gb.joblib")
            m = te.w[k, i] != 0
            p = (rf.predict_proba(Xte[m])[:, 1] + gb.predict_proba(Xte[m])[:, 1]) / 2
            auc = roc_auc_score(te.y[k, i][m], p)
            ref = meta["per_task_metrics"]["auc_roc"][t]
            if abs(auc - ref) > 1e-6:
                drift.append(f"{t}: recomputed {auc:.6f} vs metadata {ref:.6f}")
        check(not drift, "every per-task AUC reproduces from the checkpoints"
                         + (f" ({drift[:3]})" if drift else ""))

        mean_meta = meta["auc_roc"]
        mean_metrics = metrics["aggregate"]["mean_auc_roc"]
        check(abs(mean_meta - mean_metrics) < TOL,
              f"metadata and metrics agree on the mean AUC ({mean_meta:.4f})")
        check(abs(np.mean(list(meta["per_task_metrics"]["auc_roc"].values())) - mean_meta) < 1e-9,
              "the mean is the mean of the per-task values")

        smiles = [l for l in (d / "training_smiles.txt").read_text(encoding="utf-8").split("\n") if l]
        fps = np.load(d / "training_fingerprints.npy")
        # The loader reads np.load(...)['descriptors']; a matrix stored under
        # any other key is invisible to it. No allow_pickle: plain dtypes.
        desc = np.load(d / "training_descriptors.npz")
        check("descriptors" in desc.files,
              f"descriptor matrix is under the key the loader reads "
              f"(found {desc.files})")
        check(len(smiles) == meta["training_size"] == len(fps) == len(desc["descriptors"]),
              f"training arrays agree at {meta['training_size']} rows")
        check(fps.shape[1] == 2048, "fingerprints are 2048-bit")
        check(len(desc["names"]) == desc["descriptors"].shape[1],
              f"{len(desc['names'])} descriptor names match the matrix width")
        # Inference raises on a name absent from _AD_DESCRIPTOR_FUNCS, and a
        # name in the wrong position silently reads the wrong column.
        want = ["MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
                "NumRotatableBonds", "NumAromaticRings", "NumHeavyAtoms",
                "FractionCSP3", "NumRings"]
        got_names = [str(x) for x in desc["names"]]
        check(got_names == want,
              "descriptor names are the platform's own columns in its order"
              + ("" if got_names == want else f" (got {got_names})"))

        # config.json must describe these estimators, not an earlier run's.
        # The deposit this replaces claimed GB subsample 0.8 in Methods while
        # the saved models used 1.0, and no artefact recorded the parameter.
        cfg = json.load(open(d / "config.json", encoding="utf-8"))
        first = tasks[0]
        rf0 = joblib.load(d / "checkpoints" / f"{first}_rf.joblib").get_params()
        gb0 = joblib.load(d / "checkpoints" / f"{first}_gb.joblib").get_params()
        for key, (src, param) in {"rf_trees": (rf0, "n_estimators"),
                                  "rf_max_depth": (rf0, "max_depth"),
                                  "gb_trees": (gb0, "n_estimators"),
                                  "gb_max_depth": (gb0, "max_depth"),
                                  "gb_lr": (gb0, "learning_rate"),
                                  "gb_subsample": (gb0, "subsample")}.items():
            check(key in cfg and cfg[key] == src[param],
                  f"config.json {key} = {cfg.get(key, '<missing>')} matches the "
                  f"fitted estimator ({src[param]})")
        check(cfg.get("gb_subsample") == 0.8,
              f"GB subsample is 0.8 as Methods states (got {cfg.get('gb_subsample')})")
        check("versions" in cfg and "scikit_learn" in cfg.get("versions", {}),
              "config.json records the library versions that fitted the models")

        cal = np.load(d / "conformal_calibration.npz", allow_pickle=True)
        check(list(cal["task_names"]) == tasks, "calibration tasks match the model tasks")
        check(cal["val_predictions"].shape == cal["val_labels"].shape ==
              (meta["validation_size"], len(tasks)), "calibration arrays shaped correctly")

        # The fitted calibrators travel with the classifiers. A model served
        # without them loses its conformal intervals silently, and one served
        # with the previous run's would pair new scores with old quantiles.
        cm = d / "conformal_metadata.json"
        check(cm.exists(), "conformal_metadata.json written by calibration")
        if cm.exists():
            cmeta = json.load(open(cm, encoding="utf-8"))
            check(sorted(cmeta.get("tasks", [])) == sorted(tasks),
                  f"calibrated tasks are the model's own "
                  f"({len(cmeta.get('tasks', []))} of {len(tasks)})")
            # The loader reads calibrators/ first and falls back to the model
            # root, so every task needs a file in the subdirectory.
            absent = [t for t in tasks
                      if not (d / "calibrators" /
                              f"calibrator_{t.replace('-', '_').replace(' ', '_')}.json").exists()]
            check(not absent, "every task has a calibrator in calibrators/"
                              + (f" (missing {absent})" if absent else ""))

        print(f"  mean AUC {mean_meta:.4f}, balanced accuracy {meta['balanced_accuracy']:.3f} "
              f"(at 0.5: {meta['balanced_accuracy_at_0.5']:.3f})")

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
