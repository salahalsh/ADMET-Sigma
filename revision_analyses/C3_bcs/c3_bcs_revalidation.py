"""C3: BCS re-validation on the CURRENT platform code (Reviewer 2 #12).

The manuscript's 43.6% four-class accuracy was measured before the
permeability fix (ad14c8b5, 2026-10-03), which removed a LogP optimum that
penalised lipophilicity a second time and pushed class II drugs into class IV.

This script reuses the ORIGINAL 94-drug reference list and helper functions
from scripts/09_bcs_validation.py unchanged, and differs in three ways:
  1. every classification goes through the current BCSClassifier;
  2. the threshold sweep (old Part C) uses BCSClassifier(solubility_threshold=t),
     not the hard-coded permeability rule the old script used there, so the
     sweep now measures the platform;
  3. errors are decomposed by axis (solubility vs permeability) and the
     overlap with drugs used to develop the permeability fix is reported.

Input to the classifier is descriptor-only (no Deep-PK Caco-2/HIA), i.e. the
platform's behaviour when Deep-PK is unavailable.

Run: PYTHONNOUSERSITE=1 insilicox_env/Scripts/python.exe c3_bcs_revalidation.py
Outputs (this folder): c3_bcs_per_drug.csv, c3_bcs_summary.json,
                       c3_threshold_sweep.csv, c3_esol.csv, c3_run.log
"""
import csv
import importlib.util
import json
import logging
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper\scripts\09_bcs_validation.py")
TEST_HOLDOUT = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x\tests\test_bcs_permeability.py")
BENCH = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x\reference_benchmark.py")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(HERE / "c3_run.log", mode="w"), logging.StreamHandler()])
log = logging.getLogger("c3")

spec = importlib.util.spec_from_file_location("bcs09", OLD)
bcs09 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bcs09)  # runs django.setup(); defines the reference lists

from admet_x.services.bcs_classification import BCSClassifier  # noqa: E402
import os  # noqa: E402

# C3_CORRECTED=1: use the verified structures from C5b (c5_corrected_smiles.csv)
# and write every output with a _corrected suffix.
SUFFIX = ""
if os.environ.get("C3_CORRECTED") == "1":
    import pandas as _pd
    _fix = _pd.read_csv(HERE.parent / "C5_cohorts" / "c5_corrected_smiles.csv", encoding="utf-8-sig")
    _map = {r["name"]: r["smiles_corrected"] for _, r in _fix.iterrows()
            if isinstance(r["smiles_corrected"], str) and r["smiles_corrected"]}
    bcs09.BCS_REFERENCE_DRUGS = [(n, _map[n], c, s) for n, _s, c, s in bcs09.BCS_REFERENCE_DRUGS if n in _map]
    SUFFIX = "_corrected"
    for h in list(log.handlers):
        log.removeHandler(h)
    log.addHandler(logging.FileHandler(HERE / "c3_run_corrected.log", mode="w"))
from rdkit import Chem  # noqa: E402

CLASSES = ["I", "II", "III", "IV"]
HIGH_SOL = {"I", "III"}
HIGH_PERM = {"I", "II"}


def classify(clf, smi):
    props = bcs09.build_bcs_input(smi)
    if props is None:
        return None, None
    r = clf.classify(props)
    d = r.to_dict() if hasattr(r, "to_dict") else {}
    cls = str(getattr(r, "bcs_class", d.get("bcs_class", "Unknown"))).replace("Class ", "").strip()
    return cls, d


def kappa(y_true, y_pred, labels):
    idx = {c: i for i, c in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)))
    for t, p in zip(y_true, y_pred):
        if t in idx and p in idx:
            m[idx[t], idx[p]] += 1
    n = m.sum()
    po = np.trace(m) / n
    pe = (m.sum(0) * m.sum(1)).sum() / n ** 2
    return float((po - pe) / (1 - pe)), m


def adjacent(t, p):
    # Adjacent = differs on exactly one axis (solubility OR permeability).
    return (t in HIGH_SOL) == (p in HIGH_SOL) or (t in HIGH_PERM) == (p in HIGH_PERM)


def boot_ci(y_true, y_pred, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    yt, yp = np.array(y_true), np.array(y_pred)
    accs = [np.mean(yt[s] == yp[s]) for s in (rng.integers(0, len(yt), len(yt)) for _ in range(n))]
    return [float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))]


def names_in(path):
    txt = path.read_text(encoding="utf-8") if path.exists() else ""
    return {m.lower() for m in re.findall(r"['\"]([A-Za-z][A-Za-z\- ]{3,30})['\"]", txt)}


# ------------------------------------------------------------ Part A
clf = BCSClassifier()
rows, y_true, y_pred = [], [], []
for name, smi, exp_class, source in bcs09.BCS_REFERENCE_DRUGS:
    if Chem.MolFromSmiles(smi) is None:
        log.warning("skip invalid SMILES: %s", name)
        continue
    pred, d = classify(clf, smi)
    if pred not in CLASSES:
        log.warning("no class for %s: %s", name, pred)
        continue
    y_true.append(exp_class)
    y_pred.append(pred)
    rows.append({
        "drug": name, "smiles": smi, "experimental": exp_class, "predicted": pred,
        "correct": int(pred == exp_class), "adjacent_or_correct": int(adjacent(exp_class, pred)),
        "sol_axis_correct": int((exp_class in HIGH_SOL) == (pred in HIGH_SOL)),
        "perm_axis_correct": int((exp_class in HIGH_PERM) == (pred in HIGH_PERM)),
        "logS": d.get("bcs_logS"), "sol_uncertain": d.get("bcs_solubility_classification_uncertain"),
        "perm_score": d.get("bcs_permeability_score"), "source": source,
    })

k, cm = kappa(y_true, y_pred, CLASSES)
per_class = {}
for i, c in enumerate(CLASSES):
    tp = cm[i, i]
    sens = tp / cm[i].sum() if cm[i].sum() else None
    prec = tp / cm[:, i].sum() if cm[:, i].sum() else None
    f1 = 2 * sens * prec / (sens + prec) if sens and prec else 0.0
    per_class[c] = {"n_true": int(cm[i].sum()), "n_pred": int(cm[:, i].sum()),
                    "sensitivity": sens, "precision": prec, "f1": f1}

acc = float(np.mean(np.array(y_true) == np.array(y_pred)))
majority = Counter(y_true).most_common(1)[0]
holdout_names, bench_names = names_in(TEST_HOLDOUT), names_in(BENCH)
ref_names = {r["drug"].lower() for r in rows}
summary = {
    "n": len(rows),
    "class_distribution": dict(Counter(y_true)),
    "four_class_accuracy": acc,
    "accuracy_95ci_bootstrap": boot_ci(y_true, y_pred),
    "cohens_kappa": k,
    "majority_class_baseline": {"class": majority[0], "accuracy": majority[1] / len(y_true)},
    "adjacent_or_correct_accuracy": float(np.mean([r["adjacent_or_correct"] for r in rows])),
    "solubility_axis_accuracy": float(np.mean([r["sol_axis_correct"] for r in rows])),
    "permeability_axis_accuracy": float(np.mean([r["perm_axis_correct"] for r in rows])),
    "per_class": per_class,
    "confusion_matrix_rows_true_cols_pred": {"labels": CLASSES, "matrix": cm.astype(int).tolist()},
    "development_overlap": {
        "in_permeability_fix_holdout_test": sorted(ref_names & holdout_names),
        "in_reference_benchmark": sorted(ref_names & bench_names),
        "note": "Drugs that informed the 2026-10-03 permeability fix. Accuracy on the remainder is reported below.",
    },
    "input": "descriptor-only (no Deep-PK Caco-2/HIA), current BCSClassifier",
}
dev = holdout_names | bench_names
indep = [r for r in rows if r["drug"].lower() not in dev]
summary["independent_subset"] = {
    "n": len(indep),
    "four_class_accuracy": float(np.mean([r["correct"] for r in indep])) if indep else None,
}

with open(HERE / f"c3_bcs_per_drug{SUFFIX}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

# ------------------------------------------------------------ Part C sweep
sweep = []
for t in np.arange(-5.0, -2.75, 0.25):
    c = BCSClassifier(solubility_threshold=float(t))
    yt, yp = [], []
    for name, smi, exp_class, _ in bcs09.BCS_REFERENCE_DRUGS:
        pred, _ = classify(c, smi)
        if pred in CLASSES:
            yt.append(exp_class)
            yp.append(pred)
    kk, _ = kappa(yt, yp, CLASSES)
    sweep.append({"solubility_threshold_logS": round(float(t), 2), "n": len(yt),
                  "accuracy": float(np.mean(np.array(yt) == np.array(yp))), "kappa": kk})
with open(HERE / f"c3_threshold_sweep{SUFFIX}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(sweep[0].keys()))
    w.writeheader()
    w.writerows(sweep)
summary["threshold_sweep"] = sweep

# ------------------------------------------------------------ Part B ESOL
# ESOL itself did not change; re-run for completeness and record the stats.
esol_rows, esol_stats = bcs09.validate_esol_solubility()
with open(HERE / f"c3_esol{SUFFIX}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(esol_rows[0].keys()))
    w.writeheader()
    w.writerows(esol_rows)
summary["esol"] = esol_stats

json.dump(summary, open(HERE / f"c3_bcs_summary{SUFFIX}.json", "w"), indent=2, default=float)
log.info("n=%d acc=%.3f kappa=%.3f per_class=%s", len(rows), acc, k,
         {c: (v["sensitivity"] and round(v["sensitivity"], 2)) for c, v in per_class.items()})
log.info("sol-axis=%.3f perm-axis=%.3f indep n=%d acc=%s", summary["solubility_axis_accuracy"],
         summary["permeability_axis_accuracy"], summary["independent_subset"]["n"],
         summary["independent_subset"]["four_class_accuracy"])
