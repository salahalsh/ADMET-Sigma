"""C1 step 1: CDS on (A) clinical failures and (B) the 130-drug cohort.

Reviewer 1 / Reviewer 2 #10: the composite CDS did not separate approved
from withdrawn drugs; validate on compounds that FAILED IN THE CLINIC.

Part A - ClinTox held-out scaffold test set. ClinTox labels each compound
  FDA_APPROVED and CT_TOX (failed clinical trials for toxicity reasons).
  The ClinTox scaffold split the models were trained with is regenerated
  with DeepChem and VERIFIED against the shipped training SMILES; only TEST
  compounds are scored, so none was seen by any trained model.
  Caveat recorded with the results: the CDS safety dimension uses the
  ClinTox CT_TOX model's own output. Each compound is therefore also scored
  with the ClinTox inputs removed (`cds_no_clintox`), so the CDS signal can
  be judged without the model that was trained on this very endpoint.

Part B - the manuscript's 130-drug cohort (90 approved, 40 withdrawn),
  re-scored on the CURRENT code (drug-likeness filter fix fd17a8403, BCS
  permeability fix ad14c8b5, AD fix b1b1bb42, CDS threshold fix 2026-11).

Engine: ML tier (RDKit + trained models + all translational modules), no
Deep-PK, i.e. a reproducible configuration that does not depend on a
third-party service. Deep-PK-only fields (hERG, DILI, Caco-2, HIA) are absent.

Outputs: c1_split_check.json, c1_clintox_test.csv, c1_cds130.csv, c1_run.log
"""
import ast
import copy
import csv
import json
import logging
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAPER = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper")
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
DC_DIR = Path(r"D:\tmp\jcamd_C\dc_clintox")

log_path = HERE / "c1_run.log"


def note(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


log_path.write_text("", encoding="utf-8")

# ------------------------------------------------------------ split (A)
import deepchem as dc  # noqa: E402
from rdkit import Chem  # noqa: E402

DC_DIR.mkdir(parents=True, exist_ok=True)
tasks, (train, valid, test), _ = dc.molnet.load_clintox(
    featurizer="ECFP", splitter="scaffold", transformers=[],
    data_dir=str(DC_DIR), save_dir=str(DC_DIR / "save"), reload=False,
)


def canon(s):
    m = Chem.MolFromSmiles(s)
    return Chem.MolToSmiles(m) if m else s


shipped = {canon(l.strip()) for l in open(
    WEBAPP / "admet_x/trained_models/clintox/training_smiles.txt", encoding="utf-8") if l.strip()}
regen = {canon(s) for s in train.ids}
meta = json.load(open(WEBAPP / "admet_x/trained_models/clintox/metadata.json"))
check = {
    "tasks": list(tasks), "n_train": len(train), "n_valid": len(valid), "n_test": len(test),
    "metadata_sizes": {k: meta.get(k) for k in ("training_size", "validation_size", "test_size")},
    "n_shipped_training_smiles": len(shipped),
    "regen_not_in_shipped": len(regen - shipped), "shipped_not_in_regen": len(shipped - regen),
    "test_in_shipped_train": len({canon(s) for s in test.ids} & shipped),
}
json.dump(check, open(HERE / "c1_split_check.json", "w"), indent=2)
note(f"split check {check}")
if check["test_in_shipped_train"] > 0:
    note("Test compounds found in training data; stopping.")
    sys.exit(2)

# ------------------------------------------------------------- pipeline
sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402
from admet_x.services.clinical_developability import ClinicalDevelopabilityScorer  # noqa: E402

agg = ADMETAggregator()
scorer = ClinicalDevelopabilityScorer()
DIMS = ["cds_drug_likeness", "cds_metabolic_stability", "cds_safety_profile",
        "cds_permeability", "cds_physicochemical"]


def score(smi):
    r = agg.calculate(smi, engine="ML")
    rec = {k: r.get(k) for k in ["cds_score", "cds_category"] + DIMS}
    rec.update({"pri_score": r.get("pri_score"), "pri_category": r.get("pri_category"),
                "ad_status": r.get("ad_status"), "ad_clintox_status": r.get("ad_clintox_status"),
                "clintox_ct_tox": r.get("clintox_ct_tox"),
                "clintox_fda_approved": r.get("clintox_fda_approved"),
                "domain_gate": json.dumps({k: r.get(k) for k in
                                           ("domain_gate_ml", "domain_gate_clintox", "domain_gate_rules")}),
                "bcs_class": r.get("bcs_class")})
    if r.get("cds_score") is not None:
        rec["safety_flags"] = " | ".join(scorer.compute(r).safety_flags)
    # Same compound with the ClinTox inputs removed: CDS without the model
    # trained on the very endpoint Part A tests.
    if r.get("cds_score") is not None:
        r2 = copy.deepcopy(r)
        for k in list(r2):
            if k.startswith("clintox_"):
                r2.pop(k)
        cds2 = scorer.compute(r2).to_dict()
        rec["cds_no_clintox"] = cds2.get("cds_score")
        rec["cds_safety_no_clintox"] = cds2.get("cds_safety_profile")
    return rec


def run(rows, out_csv, extra_cols):
    cols = extra_cols + ["cds_score", "cds_no_clintox", "cds_category"] + DIMS + [
        "cds_safety_no_clintox", "pri_score", "pri_category", "ad_status", "ad_clintox_status",
        "clintox_ct_tox", "clintox_fda_approved", "bcs_class", "domain_gate", "safety_flags", "error"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        t0 = time.time()
        for i, row in enumerate(rows):
            try:
                rec = score(row["smiles"])
            except Exception as e:
                rec = {"error": str(e)[:200]}
            w.writerow({**row, **rec})
            f.flush()
            if i % 10 == 0:
                note(f"{out_csv.name}: {i + 1}/{len(rows)} {time.time() - t0:.0f}s")


# Part A
rows_a = []
for i, smi in enumerate(test.ids):
    y = test.y[i]
    rows_a.append({"compound_idx": i, "smiles": smi,
                   "label_fda_approved": int(y[list(tasks).index("FDA_APPROVED")]),
                   "label_ct_tox": int(y[list(tasks).index("CT_TOX")])})
run(rows_a, HERE / "c1_clintox_test.csv",
    ["compound_idx", "smiles", "label_fda_approved", "label_ct_tox"])

# Part B
tree = ast.parse((PAPER / "scripts/06_expanded_cds_validation.py").read_text(encoding="utf-8"))
lists = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
         if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
         and n.targets[0].id in ("FDA_APPROVED_DRUGS", "WITHDRAWN_DRUGS")
         and isinstance(n.value, ast.List)}
rows_b = [{"name": n, "group": "approved", "therapeutic_area": c, "withdrawal_reason": "", "smiles": s}
          for n, s, c in lists["FDA_APPROVED_DRUGS"] if s != "skip"]
rows_b += [{"name": n, "group": "withdrawn", "therapeutic_area": c, "withdrawal_reason": r, "smiles": s}
           for n, s, r, c in lists["WITHDRAWN_DRUGS"]]
note(f"CDS cohort: {sum(r['group'] == 'approved' for r in rows_b)} approved, "
     f"{sum(r['group'] == 'withdrawn' for r in rows_b)} withdrawn")
run(rows_b, HERE / "c1_cds130.csv", ["name", "group", "therapeutic_area", "withdrawal_reason", "smiles"])
note("done")
