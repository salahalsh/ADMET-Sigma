"""C5c: re-score the CDS-130, PRI-38 and PRI-50 cohorts on corrected structures.

Structures come from c5_corrected_smiles.csv (C5b). Compounds marked
"excluded" there are skipped. Outputs, next to the original runs:
  ../C1_cds_clinical/c1_cds130_corrected.csv
  ../C2_pri_rank/c2b_pri38_corrected.csv, c2b_pri50_corrected.csv
"""
import ast
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PAPER = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper")
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")

fix = pd.read_csv(HERE / "c5_corrected_smiles.csv", encoding="utf-8-sig")
SMILES = {r["name"]: r["smiles_corrected"] for _, r in fix.iterrows()
          if isinstance(r["smiles_corrected"], str) and r["smiles_corrected"]}


def lists(path):
    out = {}
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except Exception:
                pass
    return out


s06 = lists(PAPER / "scripts/06_expanded_cds_validation.py")
cds = [{"name": n, "group": "approved", "therapeutic_area": c, "withdrawal_reason": ""}
       for n, s, c in s06["FDA_APPROVED_DRUGS"] if s != "skip"]
cds += [{"name": n, "group": "withdrawn", "therapeutic_area": c, "withdrawal_reason": r}
        for n, s, r, c in s06["WITHDRAWN_DRUGS"]]

s10 = lists(PAPER / "scripts/10_pri_validation.py")
pri38 = [{"name": t[0], "group": "approved"} for t in s10["FDA_APPROVED_DRUGS"]]
pri38 += [{"name": t[0], "group": "withdrawn"} for t in s10["WITHDRAWN_DRUGS"]]

s11 = lists(PAPER / "Revised/scripts/11_expanded_pri_validation.py")
pri50 = []
for key, val in s11.items():
    if isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple)) \
            and len(val[0]) >= 2 and isinstance(val[0][1], str):
        pri50 += [{"name": t[0], "group": key} for t in val]

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

agg = ADMETAggregator()
KEYS = ["cds_score", "cds_category", "cds_drug_likeness", "cds_metabolic_stability",
        "cds_safety_profile", "cds_permeability", "cds_physicochemical",
        "pri_score", "pri_category", "pri_ad_component", "pri_ensemble_component",
        "pri_conformal_component", "pri_performance_component", "ad_status",
        "domain_gate_ml", "domain_gate_rules"]


def score(rows, out):
    res = []
    for row in rows:
        smi = SMILES.get(row["name"])
        if not smi:
            res.append({**row, "smiles": "", "error": "excluded: no verified structure"})
            continue
        try:
            r = agg.calculate(smi, engine="ML")
            res.append({**row, "smiles": smi, **{k: r.get(k) for k in KEYS}})
        except Exception as e:
            res.append({**row, "smiles": smi, "error": str(e)[:200]})
    cols = list(rows[0].keys()) + ["smiles"] + KEYS + ["error"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    print(out.name, len(res), Counter(r.get("pri_category") for r in res))


score(cds, ROOT / "C1_cds_clinical/c1_cds130_corrected.csv")
score(pri38, ROOT / "C2_pri_rank/c2b_pri38_corrected.csv")
score(pri50, ROOT / "C2_pri_rank/c2b_pri50_corrected.csv")
