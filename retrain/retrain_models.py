"""Retrain the TOX21 and ClinTox ensembles so models, metrics and paper agree.

Why: the deposited checkpoints scored a mean TOX21 AUC of 0.727 on the
regenerated scaffold test split, while metadata.json, metrics.json and Table 2
all report 0.710. The split, the featurisation and the training-set size were
each ruled out, leaving a seed difference between the run that wrote the
metrics and the run whose checkpoints were saved. Rather than pick one number,
this retrains once and writes every artefact from that single run.

Everything is deterministic: a fixed seed for both learners, DeepChem's
ScaffoldSplitter (which consumes no seed), and fingerprints generated with the
same call the platform uses at inference,
AllChem.GetMorganFingerprintAsBitVect(radius=2, nBits=2048).

Artefacts written per dataset, matching what the platform loads:
  checkpoints/<task>_rf.joblib, <task>_gb.joblib
  metadata.json      tasks, per-task metrics, optimal thresholds, sizes
  metrics.json       aggregate + per-task
  config.json        hyperparameters
  curves.json        ROC curves for Figure 2
  training_smiles.txt, training_fingerprints.npy, training_descriptors.npz
  conformal_calibration.npz   validation predictions, for the calibrators

Writes to a staging directory; nothing is installed until verify_retrain.py
confirms the artefacts reproduce their own metrics.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score, roc_curve)

RDLogger.DisableLog("rdApp.*")

SEED = 42
N_BITS, RADIUS = 2048, 2
OUT = Path(os.environ.get("ADMETS_STAGING",
                          Path(__file__).resolve().parent / "staging"))
# Where DeepChem caches the MoleculeNet downloads and the scaffold split.
# Any writable directory will do; it is populated on first run.
DC_DIR = Path(os.environ.get("ADMETS_DC_DIR",
                             Path(__file__).resolve().parent.parent / ".deepchem_cache"))

RF_KW = dict(n_estimators=500, criterion="gini", bootstrap=True,
             class_weight="balanced", random_state=SEED, n_jobs=-1)
GB_KW = dict(n_estimators=200, learning_rate=0.1, max_depth=5, subsample=0.8,
             random_state=SEED)

# Descriptors for the applicability domain; the names array is written beside
# the matrix because inference must build its vector in this exact order.
DESC = [("MolWt", Descriptors.MolWt), ("MolLogP", Descriptors.MolLogP),
        ("TPSA", Descriptors.TPSA), ("NumHDonors", Descriptors.NumHDonors),
        ("NumHAcceptors", Descriptors.NumHAcceptors),
        ("NumRotatableBonds", Descriptors.NumRotatableBonds),
        ("RingCount", Descriptors.RingCount),
        ("FractionCSP3", Descriptors.FractionCSP3),
        ("HeavyAtomCount", Descriptors.HeavyAtomCount),
        ("MolMR", Descriptors.MolMR)]


def fingerprint(smiles: str):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius=RADIUS, nBits=N_BITS)
    return np.array(fp, dtype=np.uint8), m


def featurize(ids):
    X, mols, keep = [], [], []
    for i, smi in enumerate(ids):
        fp, m = fingerprint(smi)
        if fp is None:
            continue
        X.append(fp)
        mols.append(m)
        keep.append(i)
    return np.vstack(X), mols, np.array(keep)


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    return float(thr[int(np.argmax(j))])


def run(name: str):
    import deepchem as dc
    loader = {"tox21": dc.molnet.load_tox21, "clintox": dc.molnet.load_clintox}[name]
    data_dir = DC_DIR / f"dc_{name}"
    tasks, (tr, va, te), _ = loader(featurizer="ECFP", splitter="scaffold",
                                    transformers=[], data_dir=str(data_dir),
                                    save_dir=str(data_dir / "save"), reload=True)
    tasks = list(tasks)
    print(f"\n=== {name}: {len(tasks)} tasks, "
          f"train {len(tr)} / valid {len(va)} / test {len(te)} ===")

    Xtr, mols_tr, k_tr = featurize(tr.ids)
    Xva, _, k_va = featurize(va.ids)
    Xte, _, k_te = featurize(te.ids)
    print(f"featurized {len(Xtr)}/{len(Xva)}/{len(Xte)}")

    d = OUT / name
    (d / "checkpoints").mkdir(parents=True, exist_ok=True)

    per_task, thresholds, curves = {}, {}, {}
    val_pred = np.full((len(Xva), len(tasks)), np.nan)
    val_lab = np.full((len(Xva), len(tasks)), np.nan)
    t0 = time.time()

    for i, task in enumerate(tasks):
        ytr, wtr = tr.y[k_tr, i], tr.w[k_tr, i]
        m = wtr != 0
        if m.sum() < 20 or len(np.unique(ytr[m])) < 2:
            print(f"  {task}: too few labels, skipped")
            continue
        rf = RandomForestClassifier(**RF_KW).fit(Xtr[m], ytr[m])
        gb = GradientBoostingClassifier(**GB_KW).fit(Xtr[m], ytr[m])
        joblib.dump(rf, d / "checkpoints" / f"{task}_rf.joblib")
        joblib.dump(gb, d / "checkpoints" / f"{task}_gb.joblib")

        def prob(X):
            return (rf.predict_proba(X)[:, 1] + gb.predict_proba(X)[:, 1]) / 2

        mv = va.w[k_va, i] != 0
        pv, yv = prob(Xva[mv]), va.y[k_va, i][mv]
        val_pred[np.where(mv)[0], i] = pv
        val_lab[np.where(mv)[0], i] = yv
        thresholds[task] = youden_threshold(yv, pv) if len(np.unique(yv)) > 1 else 0.5

        mt = te.w[k_te, i] != 0
        pt, yt = prob(Xte[mt]), te.y[k_te, i][mt]
        thr = thresholds[task]
        call = (pt >= thr).astype(int)
        fpr, tpr, _ = roc_curve(yt, pt)
        curves[task] = {"fpr": fpr.round(5).tolist(), "tpr": tpr.round(5).tolist()}
        tp = int(((call == 1) & (yt == 1)).sum()); fn = int(((call == 0) & (yt == 1)).sum())
        tn = int(((call == 0) & (yt == 0)).sum()); fp_ = int(((call == 1) & (yt == 0)).sum())
        per_task[task] = {
            "auc_roc": float(roc_auc_score(yt, pt)),
            "auc_pr": float(average_precision_score(yt, pt)),
            "accuracy": float(accuracy_score(yt, call)),
            "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "specificity": tn / (tn + fp_) if tn + fp_ else 0.0,
            "f1": float(f1_score(yt, call, zero_division=0)),
            "mcc": float(matthews_corrcoef(yt, call)),
            "balanced_accuracy": float(balanced_accuracy_score(yt, call)),
            "n_test": int(mt.sum()), "n_test_positive": int(yt.sum()),
        }
        print(f"  {task:16} AUC {per_task[task]['auc_roc']:.3f}  "
              f"thr {thr:.3f}  bal.acc {per_task[task]['balanced_accuracy']:.3f}")

    def mean(key):
        return float(np.mean([v[key] for v in per_task.values()]))

    # Balanced accuracy at the default 0.5 cut-off, for the manuscript's
    # "0.547 -> 0.704" comparison.
    bal_half = []
    for i, task in enumerate(tasks):
        if task not in per_task:
            continue
        # joblib.load here reads back a file this same script just wrote.
        rf = joblib.load(d / "checkpoints" / f"{task}_rf.joblib")
        gb = joblib.load(d / "checkpoints" / f"{task}_gb.joblib")
        mt = te.w[k_te, i] != 0
        p = (rf.predict_proba(Xte[mt])[:, 1] + gb.predict_proba(Xte[mt])[:, 1]) / 2
        bal_half.append(balanced_accuracy_score(te.y[k_te, i][mt], (p >= 0.5).astype(int)))

    meta = {
        "name": name, "version": "2.0-jcamd-revision",
        "dataset": name.upper(), "tasks": [t for t in tasks if t in per_task],
        "n_tasks": len(per_task), "model_type": "sklearn_ensemble",
        "featurizer": "ECFP4", "n_features": N_BITS,
        "training_date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "training_size": int(len(Xtr)), "validation_size": int(len(Xva)),
        "test_size": int(len(Xte)),
        "auc_roc": mean("auc_roc"), "auc_pr": mean("auc_pr"),
        "accuracy": mean("accuracy"), "f1_score": mean("f1"), "mcc": mean("mcc"),
        "balanced_accuracy": mean("balanced_accuracy"),
        "balanced_accuracy_at_0.5": float(np.mean(bal_half)),
        "training_time_seconds": round(time.time() - t0, 1),
        "hyperparameters": {"model_type": "sklearn_ensemble", "featurizer": "ECFP4",
                            "fp_bits": N_BITS, "fp_radius": RADIUS, "rf_trees": 500,
                            "rf_max_depth": None, "gb_trees": 200, "gb_max_depth": 5,
                            "gb_lr": 0.1, "splitter": "scaffold", "random_state": SEED},
        "optimal_thresholds": thresholds,
        "per_task_sensitivity": {k: v["sensitivity"] for k, v in per_task.items()},
        "per_task_specificity": {k: v["specificity"] for k, v in per_task.items()},
        "per_task_metrics": {
            "auc_roc": {k: v["auc_roc"] for k, v in per_task.items()},
            "auc_pr": {k: v["auc_pr"] for k, v in per_task.items()},
            "f1": {k: v["f1"] for k, v in per_task.items()},
            "mcc": {k: v["mcc"] for k, v in per_task.items()},
        },
    }
    json.dump(meta, open(d / "metadata.json", "w"), indent=2)
    json.dump({"aggregate": {f"mean_{k}": mean(k) for k in
                             ["auc_roc", "auc_pr", "accuracy", "sensitivity",
                              "specificity", "f1", "mcc", "balanced_accuracy"]},
               "per_task": per_task,
               "training_time_seconds": meta["training_time_seconds"]},
              open(d / "metrics.json", "w"), indent=2)
    json.dump(meta["hyperparameters"], open(d / "config.json", "w"), indent=2)
    json.dump(curves, open(d / "curves.json", "w"))

    # Applicability-domain inputs, from the training split only.
    (d / "training_smiles.txt").write_text(
        "\n".join(np.asarray(tr.ids)[k_tr].tolist()) + "\n", encoding="utf-8")
    np.save(d / "training_fingerprints.npy", Xtr)
    desc = np.array([[fn(m) for _, fn in DESC] for m in mols_tr], dtype=float)
    np.savez(d / "training_descriptors.npz", data=desc,
             names=np.array([n for n, _ in DESC]))

    keep_tasks = [t for t in tasks if t in per_task]
    idx = [tasks.index(t) for t in keep_tasks]
    np.savez(d / "conformal_calibration.npz",
             val_predictions=val_pred[:, idx], val_labels=val_lab[:, idx],
             task_names=np.array(keep_tasks))

    print(f"  mean AUC {meta['auc_roc']:.4f}  "
          f"bal.acc {meta['balanced_accuracy']:.3f} "
          f"(at 0.5: {meta['balanced_accuracy_at_0.5']:.3f})")
    return meta


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {n: run(n) for n in (sys.argv[1:] or ["tox21", "clintox"])}
    print("\n=== staged in", OUT, "===")
    for n, m in summary.items():
        print(f"  {n}: mean AUC {m['auc_roc']:.4f} over {m['n_tasks']} tasks")
