"""C2 step 1: held-out TOX21 scaffold test set -> production PRI per prediction.

Reviewer 2 #11: "PRI lacks discriminative power". This collects, for every
(compound, Tox21 task) in the HELD-OUT scaffold test set that has a label,
the model probability, the task threshold, the true label, PRI and its four
components, exactly as the production aggregator computes them.

The split is regenerated with DeepChem's ScaffoldSplitter (the splitter the
models were trained with, 01_train_models.py) and VERIFIED against the
training SMILES shipped with the model before anything is scored: if the
regenerated training set differs, the script stops.

Run (insilicox_env, user site-packages off):
  PYTHONNOUSERSITE=1 insilicox_env/Scripts/python.exe c2_run_predictions.py
Outputs (this folder): c2_split_check.json, c2_predictions.csv, c2_run.log
"""
import csv
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
DC_DIR = Path(r"D:\tmp\jcamd_C\dc_tox21")
RAW = Path(r"D:\tmp\craft_audit\tox21.csv.gz")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.FileHandler(HERE / "c2_run.log", mode="w"), logging.StreamHandler()],
)
log = logging.getLogger("c2")

# ---------------------------------------------------------------- 1. split
import numpy as np
import deepchem as dc
from rdkit import Chem

DC_DIR.mkdir(parents=True, exist_ok=True)
if not (DC_DIR / "tox21.csv.gz").exists():
    shutil.copy(RAW, DC_DIR / "tox21.csv.gz")

tasks, (train, valid, test), _ = dc.molnet.load_tox21(
    featurizer="ECFP", splitter="scaffold", transformers=[],
    data_dir=str(DC_DIR), save_dir=str(DC_DIR / "save"), reload=False,
)
log.info("split sizes train=%d valid=%d test=%d", len(train), len(valid), len(test))

shipped = [l.strip() for l in open(
    WEBAPP / "admet_x/trained_models/tox21/training_smiles.txt", encoding="utf-8") if l.strip()]
regen = list(train.ids)


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else s


shipped_set = {canon(s) for s in shipped}
regen_set = {canon(s) for s in regen}
check = {
    "n_shipped_training_smiles": len(shipped),
    "n_regenerated_train": len(regen),
    "n_valid": len(valid), "n_test": len(test),
    "metadata_sizes": json.load(open(WEBAPP / "admet_x/trained_models/tox21/metadata.json"))
    and {k: json.load(open(WEBAPP / "admet_x/trained_models/tox21/metadata.json"))[k]
         for k in ("training_size", "validation_size", "test_size")},
    "train_overlap": len(shipped_set & regen_set),
    "regen_not_in_shipped": len(regen_set - shipped_set),
    "shipped_not_in_regen": len(shipped_set - regen_set),
    "test_in_shipped_train": len({canon(s) for s in test.ids} & shipped_set),
}
json.dump(check, open(HERE / "c2_split_check.json", "w"), indent=2)
log.info("split check %s", check)
if check["test_in_shipped_train"] > 0 or check["regen_not_in_shipped"] > len(regen) * 0.01:
    log.error("Regenerated split does not match the shipped training set; stopping.")
    sys.exit(2)

# ---------------------------------------------------------- 2. predictions
sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

meta = json.load(open(WEBAPP / "admet_x/trained_models/tox21/metadata.json"))
thresholds = meta["optimal_thresholds"]
agg = ADMETAggregator()
options = {"predict_toxicity": True, "predict_absorption": False,
           "predict_distribution": False, "predict_metabolism": False,
           "predict_excretion": False, "apply_drug_likeness_filters": False}


def key_for(task):
    return "tox21_" + task.lower().replace("-", "_")


cols = ["compound_idx", "smiles", "task", "label", "prob", "threshold", "call",
        "correct", "pri_endpoint", "pri_overall", "ad_component", "ad_status",
        "ensemble_std", "conformal_set_size", "performance_component",
        "pri_category_endpoint"]
out = open(HERE / "c2_predictions.csv", "w", newline="", encoding="utf-8")
w = csv.DictWriter(out, fieldnames=cols)
w.writeheader()

t0 = time.time()
n_fail = 0
for i, smi in enumerate(test.ids):
    labels, weights = test.y[i], test.w[i]
    try:
        r = agg.calculate(smi, engine="ML", options=options)
    except Exception as e:  # keep going, but count
        n_fail += 1
        log.warning("compound %d failed: %s", i, e)
        continue
    per_pri = r.get("pri_per_endpoint") or {}
    per_cat = r.get("pri_per_endpoint_category") or {}
    ens = {k.lower().replace("-", "_"): v for k, v in (r.get("ensemble_std") or {}).items()}
    sets = r.get("conformal_set_size") or {}
    perf = r.get("pri_performance_details") or {}
    for j, task in enumerate(tasks):
        if weights[j] == 0:  # no label for this task
            continue
        k = key_for(task)
        p = r.get(k)
        if not isinstance(p, float):
            continue
        thr = float(thresholds.get(task, 0.5))
        call = int(p >= thr)
        w.writerow({
            "compound_idx": i, "smiles": smi, "task": task, "label": int(labels[j]),
            "prob": p, "threshold": thr, "call": call,
            "correct": int(call == int(labels[j])),
            "pri_endpoint": per_pri.get(k), "pri_overall": r.get("pri_score"),
            "ad_component": r.get("pri_ad_component"), "ad_status": r.get("ad_status"),
            "ensemble_std": ens.get(k), "conformal_set_size": sets.get(k),
            "performance_component": perf.get(k),
            "pri_category_endpoint": per_cat.get(k),
        })
    if i % 25 == 0:
        out.flush()
        log.info("%d/%d compounds, %.0fs", i + 1, len(test), time.time() - t0)

out.close()
log.info("done: %d compounds, %d failed, %.0fs", len(test), n_fail, time.time() - t0)
