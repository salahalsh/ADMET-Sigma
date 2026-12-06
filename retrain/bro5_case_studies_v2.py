"""Real ARV-110 / Cyclosporine A values for the bRo5/PROTAC case-study
paragraph, using structures verified against PubChem directly (not the
earlier attempt, which used self-typed SMILES that turned out wrong for both
compounds -- confirmed by cross-checking PubChem name resolution:
  ARV-110 / bavdegalutamide -> CID 134414307, MW 812.3 (manuscript said 657.7)
  Cyclosporine -> CID 5284373, MW 1202.6
Both SMILES below are taken verbatim from this revision's own verified
cohort files (c2b_pri50_corrected.csv, c5_corrected_smiles.csv), which match
PubChem's ConnectivitySMILES exactly.
"""
import csv
import json
import os
import sys
from pathlib import Path

WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
REV = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper\JCAMD_Revision")
HERE = Path(__file__).resolve().parent

# Read programmatically from the project's own verified sources -- never
# hand-retype a 170+ character SMILES string. The previous attempt at this
# script did exactly that for Cyclosporine A, twice, and silently introduced
# a different corruption each time (both happened to still "look" like valid
# SMILES on casual inspection but failed RDKit parsing).
_pri50 = {r["name"]: r["smiles"] for r in csv.DictReader(
    open(REV / "revision_analyses" / "C2_pri_rank" / "c2b_pri50_corrected.csv",
         encoding="utf-8-sig"))}
_cohort = {r["name"]: r["smiles_corrected"] for r in csv.DictReader(
    open(REV / "revision_analyses" / "C5_cohorts" / "c5_corrected_smiles.csv",
         encoding="utf-8-sig"))}

COMPOUNDS = {
    "ARV-110": _pri50["ARV-110"],
    "Cyclosporine_A": _cohort["Cyclosporine"],
}

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Descriptors  # noqa: E402

out = {}
for name, smi in COMPOUNDS.items():
    mol = Chem.MolFromSmiles(smi)
    assert mol is not None, f"{name}: SMILES failed to parse"
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    r = ADMETAggregator().calculate(smi, engine="ML")
    keep = {k: v for k, v in r.items()
           if k.startswith(("pri_", "cds_", "ddi_", "ad_", "domain_gate", "bro5_",
                            "chameleonicity", "macrocycle", "comparative_",
                            "formulation_"))
           or k in ("molecular_weight", "logp", "tpsa", "lipinski_violations",
                    "warhead_type", "e3_ligase")}
    out[name] = {"smiles": smi, "mw_rdkit": mw, "logp_rdkit": logp, **keep}
    print(f"\n== {name}  (MW {mw:.1f}, LogP {logp:.2f}) ==")
    for k in sorted(keep):
        print(f"  {k:32} {keep[k]}")

json.dump(out, open(HERE / "bro5_case_studies_v2.json", "w"), indent=2, default=str)
print("\nwrote", HERE / "bro5_case_studies_v2.json")
