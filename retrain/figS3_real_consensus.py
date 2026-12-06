"""Real inter-engine consensus data for Figure S3's 20 reference drugs.

No generator script for the shipped figS3_consensus_heatmap.pdf exists
anywhere in the project, and its 4 columns (Physicochemical,
Absorption/Distribution, Metabolism, Toxicity) do not correspond to the
domains consensus_scoring.py actually defines (physicochemical, clinical,
toxicity -- confirmed by reading PROPERTY_DOMAINS directly, not assumed).

This queries the live MULTI engine for all 20 drugs and records whatever
consensus data genuinely comes back: overall_agreement, per-property
agreement (whichever properties happen to overlap for that compound, which
depends on which engines responded -- Deep-PK is down roughly 30% of the
time per the manuscript's own measurement), and the disagreement flags the
service itself raises. Nothing here is assumed; the figure built from this
file's output will show only what this script actually recorded.

Structures: verified against PubChem via C5_cohorts/c5_corrected_smiles.csv
(14 drugs already structure-verified for this revision) plus
reference_benchmark.py (Aspirin, Metformin, Ibuprofen, Diazepam, Caffeine)
plus Paclitaxel (PubChem CID 36314, fetched directly -- not in either local
list).
"""
import csv
import json
import os
import sys
from pathlib import Path

WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
REV = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper\JCAMD_Revision")
HERE = Path(__file__).resolve().parent

# From reference_benchmark.py, already verified in the project's own library.
FROM_REFERENCE_BENCHMARK = {
    "Aspirin": "CC(=O)OC1=CC=CC=C1C(=O)O",
    "Metformin": "CN(C)C(=N)N=C(N)N",
    "Ibuprofen": "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",
    "Diazepam": "CN1C(=O)CN=C(C2=C1C=CC(=C2)Cl)C3=CC=CC=C3",
    "Caffeine": "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
}
# PubChem CID 36314, fetched directly for this script: not in any local
# verified list.
PACLITAXEL = ("CC1=C2C(C(=O)C3(C(CC4C(C3C(C(C2(C)C)(CC1OC(=O)C(C(C5=CC=CC=C5)"
             "NC(=O)C6=CC=CC=C6)O)O)OC(=O)C7=CC=CC=C7)(CO4)OC(=O)C)O)C)OC(=O)C")

COHORT_NAMES = ["Atorvastatin", "Omeprazole", "Amlodipine", "Metoprolol",
                "Simvastatin", "Losartan", "Amoxicillin", "Ciprofloxacin",
                "Fluoxetine", "Warfarin", "Cyclosporine", "Acetaminophen",
                "Imatinib", "Digoxin"]


def load_cohort_smiles():
    rows = {r["name"]: r["smiles_corrected"] for r in csv.DictReader(
        open(REV / "revision_analyses" / "C5_cohorts" / "c5_corrected_smiles.csv",
             encoding="utf-8-sig"))}
    missing = [n for n in COHORT_NAMES if n not in rows]
    if missing:
        raise SystemExit(f"not found in c5_corrected_smiles.csv: {missing}")
    return {n: rows[n] for n in COHORT_NAMES}


COMPOUNDS = {**FROM_REFERENCE_BENCHMARK, **load_cohort_smiles(),
            "Paclitaxel": PACLITAXEL}
assert len(COMPOUNDS) == 20, f"expected 20, got {len(COMPOUNDS)}"

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

out = {}
for name, smi in COMPOUNDS.items():
    print(f"\n== {name} ==")
    r = ADMETAggregator().calculate(smi, engine="MULTI")
    cs = r.get("consensus_scoring", {})
    rec = {
        "smiles": smi,
        "engines_used": cs.get("engines_used"),
        "engines_absent": cs.get("engines_absent"),
        "overall_agreement": cs.get("overall_agreement"),
        "overall_confidence": cs.get("overall_confidence"),
        "per_property_agreement": r.get("consensus_agreement"),
        "disagreement_flags": r.get("consensus_disagreements"),
    }
    out[name] = rec
    print(f"  engines: {rec['engines_used']}  (absent: {rec['engines_absent']})")
    print(f"  overall_agreement: {rec['overall_agreement']}")
    if rec["per_property_agreement"]:
        for k, v in rec["per_property_agreement"].items():
            print(f"    {k}: {v}")

json.dump(out, open(HERE / "figS3_real_consensus.json", "w"), indent=2, default=str)
print("\nwrote", HERE / "figS3_real_consensus.json")
