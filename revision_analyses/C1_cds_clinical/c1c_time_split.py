"""C1c: time-split check on drugs approved AFTER the training data (Reviewer 1).

Reviewer 1: the case studies (e.g. simvastatin) are well represented in the
training data, so they are not a prospective assessment; suggests a time
split. This builds the most prospective set public data allows:

  * ChEMBL small molecules, max_phase 4, oral, first_approval >= 2023
    (Tox21 and ClinTox predate 2017; the models were trained 2026-02 on
    those fixed benchmarks, so none of these compounds can be in them);
  * kept only if the nearest Tox21/ClinTox training compound has ECFP4
    Tanimoto < 0.40, so the set is also structurally novel.

All of these compounds were APPROVED, so this set has no negatives and
cannot measure discrimination. It answers a narrower question that the
reviewers raise: on genuinely new approved drugs, where do CDS, PRI and the
domain gate place them, compared with the 90 established approved drugs?

Public ChEMBL REST API; nothing identifying is sent. Cached in D:\\tmp.
Outputs: c1c_candidates.csv, c1c_time_split.csv, c1c_run.log
"""
import csv
import hashlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
CACHE = Path(r"D:\tmp\jcamd_C\cache")
CACHE.mkdir(parents=True, exist_ok=True)
log_path = HERE / "c1c_run.log"
log_path.write_text("", encoding="utf-8")
MIN_YEAR, MAX_SIM = 2023, 0.40


def note(m):
    line = time.strftime("%H:%M:%S ") + m
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def get_json(url):
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            key.write_text(json.dumps(data), encoding="utf-8")
            return data
        except Exception:
            time.sleep(2 * (attempt + 1))
    return None


# ------------------------------------------------------------ candidates
url = ("https://www.ebi.ac.uk/chembl/api/data/molecule.json?max_phase=4"
       f"&first_approval__gte={MIN_YEAR}&molecule_type=Small%20molecule&limit=1000")
mols = []
while url:
    d = get_json(url)
    if not d:
        break
    mols += d.get("molecules", [])
    nxt = (d.get("page_meta") or {}).get("next")
    url = "https://www.ebi.ac.uk" + nxt if nxt else None
note(f"ChEMBL small molecules approved >= {MIN_YEAR}: {len(mols)}")

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
train_fps = []
for ds in ("tox21", "clintox"):
    for s in open(WEBAPP / f"admet_x/trained_models/{ds}/training_smiles.txt", encoding="utf-8"):
        m = Chem.MolFromSmiles(s.strip())
        if m:
            train_fps.append(gen.GetFingerprint(m))
note(f"training fingerprints: {len(train_fps)}")

cands = []
for m in mols:
    structs = m.get("molecule_structures") or {}
    smi = structs.get("canonical_smiles")
    if not smi or not m.get("oral"):
        continue
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        continue
    sims = DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mol), train_fps)
    cands.append({"chembl_id": m["molecule_chembl_id"], "name": m.get("pref_name"),
                  "first_approval": m.get("first_approval"), "smiles": smi,
                  "max_tanimoto_to_training": round(float(max(sims)), 3)})
with open(HERE / "c1c_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(cands[0].keys()))
    w.writeheader()
    w.writerows(cands)
novel = [c for c in cands if c["max_tanimoto_to_training"] < MAX_SIM]
note(f"oral with structure: {len(cands)}; structurally novel (max Tc < {MAX_SIM}): {len(novel)}")

# ------------------------------------------------------------- scoring
sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

agg = ADMETAggregator()
DIMS = ["cds_drug_likeness", "cds_metabolic_stability", "cds_safety_profile",
        "cds_permeability", "cds_physicochemical"]
cols = list(novel[0].keys()) + ["cds_score", "cds_category"] + DIMS + [
    "pri_score", "pri_category", "ad_status", "domain_gate_ml", "domain_gate_rules", "bcs_class", "error"]
with open(HERE / "c1c_time_split.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for i, c in enumerate(novel):
        try:
            r = agg.calculate(c["smiles"], engine="ML")
            rec = {k: r.get(k) for k in cols if k in r}
        except Exception as e:
            rec = {"error": str(e)[:200]}
        w.writerow({**c, **rec})
        f.flush()
        if i % 10 == 0:
            note(f"scored {i + 1}/{len(novel)}")
note("done")
