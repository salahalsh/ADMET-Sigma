"""Full current ADMET-Sigma profile for simvastatin, for rebuilding Figure 6.

Uses the structure verified against PubChem (C25H38O5), not the C24H36O6 that
the original cohort carried. Writes simvastatin_profile.json.
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")

fix = pd.read_csv(HERE.parent / "C5_cohorts" / "c5_corrected_smiles.csv", encoding="utf-8-sig")
smi = fix.loc[fix.name == "Simvastatin", "smiles_corrected"].iloc[0]

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

r = ADMETAggregator().calculate(smi, engine="ML")

keep = {}
for k, v in r.items():
    if k.startswith(("pri_", "cds_", "bcs_", "ddi_", "aop_", "ad_", "domain_gate")) \
            or k in ("molecular_weight", "logp", "tpsa", "hbd", "hba", "smiles",
                     "lipinski_violations", "rotatable_bonds", "molecular_formula"):
        try:
            json.dumps(v)
            keep[k] = v
        except TypeError:
            keep[k] = str(v)

keep["_smiles_used"] = smi
json.dump(keep, open(HERE / "simvastatin_profile.json", "w"), indent=1, default=str)

print("SMILES:", smi)
for k in sorted(keep):
    v = keep[k]
    if isinstance(v, (str, int, float, bool)) or v is None:
        print(f"  {k:34} {v}")
    else:
        print(f"  {k:34} {str(v)[:150]}")
