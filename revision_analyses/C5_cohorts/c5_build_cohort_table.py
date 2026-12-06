"""C5: cohort transparency table + structure verification (Reviewer 2 #8).

Collects every drug cohort used in the manuscript straight from the scripts
that produced the results (parsed with `ast`, nothing executed):
  * CDS 130 (90 approved + 40 withdrawn)   scripts/06_expanded_cds_validation.py
  * PRI 38  (25 approved + 13 withdrawn)   scripts/10_pri_validation.py
  * PRI 50-compound chemical-class study   Revised/scripts/11_expanded_pri_validation.py
  * BCS 94                                 scripts/09_bcs_validation.py
  * comparative-profiling reference library  admet_x/services/comparative_profiling.py

For every unique name it then
  1. checks the SMILES used against PubChem by NAME: InChIKey connectivity
     block (first 14 characters, largest fragment) must match;
  2. pulls ChEMBL max phase, first approval year, and withdrawal records
     (drug_warning, warning_type = Withdrawn: year, country, class).

Public REST endpoints, no account, no contact address sent. Responses are
cached under D:\\tmp\\jcamd_C\\cache so re-runs do not hit the services.

Outputs (this folder): c5_cohort_membership.csv, c5_compound_table.csv,
c5_structure_mismatches.csv, c5_summary.json, c5_run.log
"""
import ast
import csv
import hashlib
import json
import logging
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
PAPER = Path(r"D:\0. Research\2026\insilicosigma papers\ADMET-X paper")
APP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x")
CACHE = Path(r"D:\tmp\jcamd_C\cache")
CACHE.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(HERE / "c5_run.log", mode="w"), logging.StreamHandler()])
log = logging.getLogger("c5")


def assigned_lists(path):
    """{NAME: literal list} for every top-level `NAME = [...]` in a file."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                val = ast.literal_eval(node.value)
            except Exception:
                continue
            if isinstance(val, (list, tuple, dict)):
                out[node.targets[0].id] = val
    return out


def rows_from(seq):
    """Normalise tuples/dicts into dicts with name + smiles + extras."""
    rows = []
    for item in seq:
        if isinstance(item, dict):
            name = item.get("name") or item.get("drug")
            smi = item.get("smiles")
            extra = {k: v for k, v in item.items() if k not in ("name", "drug", "smiles")}
        else:
            item = list(item)
            name, smi, extra = item[0], item[1], {"f%d" % i: v for i, v in enumerate(item[2:], 2)}
        if smi and smi != "skip":
            rows.append({"name": str(name), "smiles": str(smi), **extra})
    return rows


membership = []


def add(cohort, group, rows, fields=None):
    for r in rows:
        rec = {"cohort": cohort, "group": group, "name": r["name"], "smiles": r["smiles"]}
        for src, dst in (fields or {}).items():
            rec[dst] = r.get(src)
        membership.append(rec)


s06 = assigned_lists(PAPER / "scripts/06_expanded_cds_validation.py")
add("CDS_130", "approved", rows_from(s06["FDA_APPROVED_DRUGS"]), {"f2": "therapeutic_area"})
add("CDS_130", "withdrawn", rows_from(s06["WITHDRAWN_DRUGS"]),
    {"f2": "withdrawal_reason_in_script", "f3": "therapeutic_area"})

s10 = assigned_lists(PAPER / "scripts/10_pri_validation.py")
add("PRI_38", "approved", rows_from(s10["FDA_APPROVED_DRUGS"]))
add("PRI_38", "withdrawn", rows_from(s10["WITHDRAWN_DRUGS"]))

s11 = assigned_lists(PAPER / "Revised/scripts/11_expanded_pri_validation.py")
for key, val in s11.items():
    if isinstance(val, dict):
        for grp, seq in val.items():
            if isinstance(seq, (list, tuple)) and seq and isinstance(seq[0], (list, tuple, dict)):
                add("PRI_50_classes", f"{key}:{grp}", rows_from(seq))
    elif isinstance(val, (list, tuple)) and val and isinstance(val[0], (list, tuple, dict)):
        add("PRI_50_classes", key, rows_from(val))

s09 = assigned_lists(PAPER / "scripts/09_bcs_validation.py")
add("BCS_94", "reference", rows_from(s09["BCS_REFERENCE_DRUGS"]),
    {"f2": "experimental_bcs_class", "f3": "bcs_source"})

scp = assigned_lists(APP / "services/comparative_profiling.py")
add("COMPARATIVE_LIBRARY", "reference", rows_from(scp.get("REFERENCE_DRUGS", [])))

counts = defaultdict(int)
for m in membership:
    counts[(m["cohort"], m["group"])] += 1
log.info("cohort sizes: %s", dict(counts))


# ------------------------------------------------------------- web lookups
def get_json(url):
    key = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".json")
    if key.exists():
        return json.loads(key.read_text(encoding="utf-8"))
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    data = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                data = {"_status": 404}
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception:
            time.sleep(1.5 * (attempt + 1))
    if data is None:
        return None  # do not cache failures
    key.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.25)  # stay well under PubChem's 5 requests/s
    return data


def ik14(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = rdMolStandardize.LargestFragmentChooser().choose(m)
    return Chem.MolToInchiKey(m)[:14]


def pubchem(name):
    q = urllib.parse.quote(name)
    d = get_json(f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{q}/property/InChIKey,CanonicalSMILES/JSON")
    try:
        props = d["PropertyTable"]["Properties"]
        return [(p["InChIKey"][:14], p.get("CanonicalSMILES") or p.get("ConnectivitySMILES"), p["CID"]) for p in props]
    except Exception:
        return []


def chembl(name):
    q = urllib.parse.quote(name.upper())
    d = get_json(f"https://www.ebi.ac.uk/chembl/api/data/molecule.json?pref_name__iexact={q}&limit=5")
    mols = (d or {}).get("molecules") or []
    if not mols:
        return {}
    m = sorted(mols, key=lambda x: -(float(x.get("max_phase") or 0)))[0]
    cid = m["molecule_chembl_id"]
    w = get_json(f"https://www.ebi.ac.uk/chembl/api/data/drug_warning.json?molecule_chembl_id={cid}&limit=50")
    warns = [x for x in (w or {}).get("drug_warnings", []) if (x.get("warning_type") or "").lower() == "withdrawn"]
    years = [x.get("warning_year") for x in warns if x.get("warning_year")]
    return {
        "chembl_id": cid, "max_phase": m.get("max_phase"), "first_approval": m.get("first_approval"),
        "chembl_withdrawn": bool(warns),
        "withdrawn_first_year": min(years) if years else None,
        "withdrawn_countries": "; ".join(sorted({c for x in warns for c in (x.get("warning_country") or "").split("; ") if c})),
        "withdrawn_classes": "; ".join(sorted({x.get("warning_class") for x in warns if x.get("warning_class")})),
    }


def lookup(nm, smiles):
    ours = ik14(smiles)
    pc = pubchem(nm)
    pc_keys = {k for k, _, _ in pc}
    status = ("smiles_invalid" if ours is None else
              "not_found_in_pubchem" if not pc else
              "match" if ours in pc_keys else "MISMATCH")
    rec = {"name": nm, "smiles_used": smiles, "inchikey14_used": ours,
           "pubchem_cid": pc[0][2] if pc else None, "pubchem_inchikey14": pc[0][0] if pc else None,
           "pubchem_smiles": pc[0][1] if pc else None, "structure_check": status}
    rec.update(chembl(nm))
    return rec


# ChEMBL answers slowly (several seconds per request), so look up in
# parallel; four workers keep PubChem under its 5 requests/s limit.
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

first_smiles = {}
for m in membership:
    first_smiles.setdefault(m["name"], m["smiles"])
compound = {}
with ThreadPoolExecutor(max_workers=4) as pool:
    for rec in pool.map(lambda kv: lookup(*kv), first_smiles.items()):
        compound[rec["name"]] = rec
        log.info("%-28s %-22s phase=%s withdrawn=%s %s", rec["name"], rec["structure_check"],
                 rec.get("max_phase"), rec.get("chembl_withdrawn"), rec.get("withdrawn_first_year") or "")
# Keep the original first-seen order for the output table.
compound = {nm: compound[nm] for nm in first_smiles}

# ---------------------------------------------------------------- write
fields_m = sorted({k for m in membership for k in m}, key=lambda k: ["cohort", "group", "name", "smiles"].index(k)
                  if k in ("cohort", "group", "name", "smiles") else 99)
with open(HERE / "c5_cohort_membership.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields_m)
    w.writeheader()
    w.writerows(membership)

fields_c = list(next(iter(compound.values())).keys())
for r in compound.values():
    for k in r:
        if k not in fields_c:
            fields_c.append(k)
with open(HERE / "c5_compound_table.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields_c)
    w.writeheader()
    w.writerows(compound.values())

bad = [r for r in compound.values() if r["structure_check"] != "match"]
with open(HERE / "c5_structure_mismatches.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields_c)
    w.writeheader()
    w.writerows(bad)

by_cohort = defaultdict(lambda: defaultdict(int))
for m in membership:
    by_cohort[m["cohort"]][compound[m["name"]]["structure_check"]] += 1
withdrawn_check = defaultdict(int)
for m in membership:
    if m["cohort"] == "CDS_130" and m["group"] == "withdrawn":
        withdrawn_check["chembl_withdrawn=" + str(compound[m["name"]].get("chembl_withdrawn"))] += 1
summary = {
    "cohort_sizes": {f"{c}/{g}": n for (c, g), n in counts.items()},
    "unique_compounds": len(compound),
    "structure_check_by_cohort": {k: dict(v) for k, v in by_cohort.items()},
    "cds130_withdrawn_vs_chembl_withdrawn_record": dict(withdrawn_check),
    "n_mismatch_or_missing": len(bad),
}
json.dump(summary, open(HERE / "c5_summary.json", "w"), indent=2, default=str)
log.info("summary %s", json.dumps(summary, default=str))
