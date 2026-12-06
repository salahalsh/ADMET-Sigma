"""C5b: corrected structures for every cohort compound whose SMILES is wrong.

c5_build_cohort_table.py found that ~40% of the cohort SMILES do not encode
the named drug (InChIKey connectivity block differs from PubChem's record for
that name; stereochemistry and counter-ions are already excluded from the
comparison). Examples confirmed by hand: lidocaine had ONE ring methyl
(lidocaine is 2,6-dimethyl), testosterone lacked the C4=C5 double bond,
atorvastatin had the phenyl and 4-fluorophenyl swapped on the pyrrole.

Rule: keep our SMILES when it matches; otherwise use PubChem's SMILES for the
name; exclude the compound when PubChem has no record or the name is not a
single small molecule (salts named as such are kept, their largest fragment
is what every module scores). Every substitution is listed for review.

Output: c5_corrected_smiles.csv  (name, smiles_original, smiles_corrected,
        action, pubchem_cid)
"""
import csv
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
c = pd.read_csv(HERE / "c5_compound_table.csv", encoding="utf-8-sig")

rows = []
for _, r in c.iterrows():
    status, pc = r["structure_check"], r.get("pubchem_smiles")
    pc_ok = isinstance(pc, str) and Chem.MolFromSmiles(pc) is not None
    if status == "match":
        rows.append((r["name"], r["smiles_used"], r["smiles_used"], "kept (verified)", r["pubchem_cid"]))
    elif pc_ok:
        rows.append((r["name"], r["smiles_used"], pc, f"replaced ({status})", r["pubchem_cid"]))
    else:
        rows.append((r["name"], r["smiles_used"], "", f"excluded ({status}, no usable PubChem record)", r.get("pubchem_cid")))

with open(HERE / "c5_corrected_smiles.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["name", "smiles_original", "smiles_corrected", "action", "pubchem_cid"])
    w.writerows(rows)

df = pd.DataFrame(rows, columns=["name", "orig", "corr", "action", "cid"])
print(df["action"].str.split(" ").str[0].value_counts().to_dict())
print(df[df.action.str.startswith("excluded")][["name", "action"]].to_string(index=False))
