"""Refresh the Cyclosporine A / ARV-110 bRo5 case-study numbers after retraining.

These two compounds are quoted by hand in the bRo5/PROTAC subsection
(Cyclosporine A: CDS 27.2, PRI 0.463; ARV-110: CDS 32.2, PRI 0.469, AD
component 0.28) and were never covered by presubmission_check.py or by the
revision_analyses scripts. Queries the production aggregator directly, the
same way simvastatin_profile.py does, rather than trust the chemical-class
study's CSV, whose domain-gate and category conventions are not obviously
the ones the prose describes.
"""
import json
import os
import sys
from pathlib import Path

WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
HERE = Path(__file__).resolve().parent

COMPOUNDS = {
    "Cyclosporine_A": ("CC(C)CC1NC(=O)C(CC(C)C)N(C)C(=O)C(C(C)CC=CC)OC(=O)C(C(C)C)"
                       "N(C)C(=O)C(CC(C)C)N(C)C(=O)C(CC(C)C)NC(=O)C(C)NC(=O)C(CC(C)C)"
                       "N(C)C(=O)C(CC(C)C)N(C)C(=O)C(CC=CC)N(C)C(=O)C(C)NC1=O"),
    "ARV-110": ("CC(C)c1c(C)nn(-c2ccc(C3CCC(c4cnc5ccc(-c6ccc7c(c6)C(=O)N(C6CCC(=O)NC6=O)"
               "C7=O)nn5c4)CC3)cc2)c1=O"),
}

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

out = {}
for name, smi in COMPOUNDS.items():
    r = ADMETAggregator().calculate(smi, engine="ML")
    keep = {k: v for k, v in r.items()
           if k.startswith(("pri_", "cds_", "ddi_", "ad_", "domain_gate"))
           or k in ("molecular_weight", "logp", "tpsa")}
    out[name] = keep
    print(f"\n== {name} ==")
    for k in ("ad_status", "domain_gate_ml", "pri_score", "pri_category",
             "pri_ad_component", "pri_ensemble_component",
             "pri_conformal_component", "pri_performance_component",
             "cds_score", "cds_category", "cds_metabolic_stability",
             "cds_safety_profile", "cds_physicochemical", "ddi_risk_score",
             "ddi_risk_category", "ddi_n_cyp_interactions"):
        print(f"  {k:28} {keep.get(k)}")

json.dump(out, open(HERE / "bro5_case_studies.json", "w"), indent=2, default=str)
print("\nwrote", HERE / "bro5_case_studies.json")
