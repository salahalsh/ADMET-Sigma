"""Real, liver-specific AOP data for Figure 8 panel C ("Hepatotoxicity Risk").

The shipped panel's five bar values were synthetic placeholders (its source
script, Revised/scripts/regenerate_figures.py, prints "All data is
SYNTHETIC/PLACEHOLDER" on every run) on a 0-1 axis that doesn't match
aop_risk_score (an organ-mixed aggregate that runs well past 1, confirmed
empirically on Troglitazone: 18.4).

What IS real and organ-tagged: each triggered pathway carries its own
aop_N_organ and aop_N_confidence (0-1), confirmed directly by querying the
engine (Troglitazone, a documented hepatotoxicant, correctly surfaces
AOP:25 "Mitochondrial dysfunction leading to liver injury", organ=liver,
confidence=0.51). This script takes, per compound, the confidence of the
highest-confidence LIVER-tagged pathway among the ones the engine details
(aop_1 through aop_5; it documents at most 5 even when more trigger), or 0.0
if none of the detailed pathways is liver-tagged -- itself a real result
(absence of this specific mechanistic signal), not a placeholder.

Structures: Troglitazone, Aspirin, Metformin verified via
admet_x/reference_benchmark.py; Acetaminophen via this revision's
PubChem-verified cohort (c5_corrected_smiles.csv); Isoniazid via PubChem
CID 3767, fetched directly (not in either local list).
"""
import json
import os
import sys
from pathlib import Path

WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
HERE = Path(__file__).resolve().parent

COMPOUNDS = {
    "Troglitazone": "CC1=C(C2=C(CCC(O2)(C)COC3=CC=C(C=C3)CC4C(=O)NC(=O)S4)C(=C1O)C)C",
    "Acetaminophen": "CC(=O)Nc1ccc(O)cc1",
    "Isoniazid": "C1=CN=CC=C1C(=O)NN",       # PubChem CID 3767
    "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Metformin": "CN(C)C(=N)N=C(N)N",
}

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

out = {}
print(f"{'compound':16}{'liver conf.':>12}  n_triggered  pathways detailed")
for name, smi in COMPOUNDS.items():
    r = ADMETAggregator().calculate(smi, engine="ML")
    pathways = []
    for i in range(1, 6):
        if f"aop_{i}_id" not in r:
            break
        pathways.append({
            "id": r[f"aop_{i}_id"], "organ": r[f"aop_{i}_organ"],
            "confidence": r[f"aop_{i}_confidence"], "name": r[f"aop_{i}_name"],
        })
    liver = [p for p in pathways if p["organ"] == "liver"]
    liver_conf = max((p["confidence"] for p in liver), default=0.0)
    out[name] = {
        "smiles": smi, "liver_aop_confidence": liver_conf,
        "liver_pathway": liver[0]["id"] if liver else None,
        "n_triggered_total": r.get("aop_n_triggered"),
        "pathways_detailed": pathways,
        "ad_status": r.get("ad_status"),
    }
    print(f"{name:16}{liver_conf:12.3f}  {r.get('aop_n_triggered')!s:>11}  "
         f"{[p['id'] for p in pathways]}")

json.dump(out, open(HERE / "fig8_real_aop_scores.json", "w"), indent=2, default=str)
print("\nwrote", HERE / "fig8_real_aop_scores.json")
