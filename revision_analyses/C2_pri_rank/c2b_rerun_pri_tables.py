"""C2b: re-run the manuscript's PRI tables on the corrected code.

The manuscript's PRI numbers (38-drug Table 4: all "Moderate", AD 0.329,
performance 0.420 with SD 0.000; and the 50-compound chemical-class study)
were produced while
  * the AD descriptor columns were misaligned (fixed b1b1bb42, 2026-10-03),
    so the distance and leverage parts of AD scored 0 for every compound;
  * the performance component fell back to the mean AUC for every endpoint;
  * no Tox21/ClinTox prediction reached the conformal calibrators;
  * PRI also averaged non-task keys (organ blends, tox21_model_auc):
    the old output reports pri_n_endpoints = 16, there are 14 model tasks.
(PRI fixes: 2026-11, this revision.) Same compound lists, same engine.

Outputs: c2b_pri38.csv, c2b_pri50.csv, c2b_summary.json
"""
import ast
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PAPER = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper")
WEBAPP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")


def lists(path):
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            try:
                out[n.targets[0].id] = ast.literal_eval(n.value)
            except Exception:
                pass
    return out


s10 = lists(PAPER / "scripts/10_pri_validation.py")
pri38 = [{"name": t[0], "smiles": t[1], "group": "approved"} for t in s10["FDA_APPROVED_DRUGS"]]
pri38 += [{"name": t[0], "smiles": t[1], "group": "withdrawn"} for t in s10["WITHDRAWN_DRUGS"]]

s11 = lists(PAPER / "Revised/scripts/11_expanded_pri_validation.py")
pri50 = []
for key, val in s11.items():
    seqs = val.items() if isinstance(val, dict) else [(None, val)]
    for grp, seq in seqs:
        if isinstance(seq, (list, tuple)) and seq and isinstance(seq[0], (list, tuple)) \
                and len(seq[0]) >= 2 and isinstance(seq[0][1], str):
            for t in seq:
                pri50.append({"name": t[0], "smiles": t[1], "group": grp or key})

sys.path.insert(0, str(WEBAPP))
os.chdir(WEBAPP)
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "insilicox.settings")
import django  # noqa: E402
django.setup()
from admet_x.services import ADMETAggregator  # noqa: E402

agg = ADMETAggregator()
COMP = ["pri_score", "pri_category", "pri_ad_component", "pri_ensemble_component",
        "pri_conformal_component", "pri_performance_component", "pri_n_endpoints",
        "ad_status", "domain_gate_ml", "domain_gate_rules"]


def run(rows, out):
    res = []
    for row in rows:
        try:
            r = agg.calculate(row["smiles"], engine="ML")
            rec = {**row, **{k: r.get(k) for k in COMP}}
            cats = Counter((r.get("pri_per_endpoint_category") or {}).values())
            rec["endpoint_categories"] = json.dumps(dict(cats))
        except Exception as e:
            rec = {**row, "error": str(e)[:200]}
        res.append(rec)
    cols = ["name", "group", "smiles"] + COMP + ["endpoint_categories", "error"]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(res)
    return res


def stats(res, by_group=False):
    def block(rs):
        out = {"n": len(rs), "category_counts": dict(Counter(r.get("pri_category") for r in rs))}
        for k in COMP[:1] + COMP[2:6]:
            v = np.array([float(r[k]) for r in rs if isinstance(r.get(k), (int, float))])
            if len(v):
                out[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                          "min": float(v.min()), "max": float(v.max()), "n": int(len(v))}
        return out
    if not by_group:
        return block(res)
    groups = sorted({r["group"] for r in res})
    return {g: block([r for r in res if r["group"] == g]) for g in groups}


r38 = run(pri38, HERE / "c2b_pri38.csv")
r50 = run(pri50, HERE / "c2b_pri50.csv")
summary = {"pri38_all": stats(r38), "pri38_by_group": stats(r38, True),
           "pri50_by_class": stats(r50, True), "n50": len(r50)}
json.dump(summary, open(HERE / "c2b_summary.json", "w"), indent=2, default=float)
print(json.dumps(summary, indent=1, default=float)[:3000])
