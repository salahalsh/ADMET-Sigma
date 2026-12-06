"""C5d: structure check per cohort ENTRY, not per drug name.

c5_build_cohort_table.py checked one SMILES per name (the first seen). When
the same drug appears in two cohorts with different SMILES, the second string
went unchecked (found when a library test caught levofloxacin, fexofenadine
and spironolactone). This re-checks every (cohort, group, name, SMILES) row
against the PubChem connectivity key already cached in c5_compound_table.csv.
No network access.

Output: c5_entry_check.csv, c5_entry_summary.json
"""
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
m = pd.read_csv(HERE / "c5_cohort_membership.csv", encoding="utf-8-sig")
c = pd.read_csv(HERE / "c5_compound_table.csv", encoding="utf-8-sig")
pc = dict(zip(c.name, c.pubchem_inchikey14))
chooser = rdMolStandardize.LargestFragmentChooser()


def ik14(s):
    mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return Chem.MolToInchiKey(chooser.choose(mol))[:14] if mol else None


def status(row):
    ours, ref = ik14(row.smiles), pc.get(row["name"])
    if ours is None:
        return "smiles_invalid"
    if not isinstance(ref, str):
        return "not_found_in_pubchem"
    return "match" if ours == ref else "MISMATCH"


m["structure_check"] = m.apply(status, axis=1)
m.to_csv(HERE / "c5_entry_check.csv", index=False, encoding="utf-8-sig")
summary = {cohort: g.structure_check.value_counts().to_dict() for cohort, g in m.groupby("cohort")}
summary["_total"] = m.structure_check.value_counts().to_dict()
json.dump(summary, open(HERE / "c5_entry_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=1))
