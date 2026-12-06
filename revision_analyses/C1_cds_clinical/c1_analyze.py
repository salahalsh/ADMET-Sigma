"""C1 step 2: statistics for CDS on clinical failures, the 130 cohort, time split.

For each comparison (higher CDS expected for the "good" group):
  AUROC (good group = positive class) with a 2000-replicate bootstrap CI,
  two-sided Mann-Whitney p, rank-biserial r, group medians/IQR, and for the
  five dimensions Holm-adjusted p. Compounds whose CDS is withheld by the
  domain gate are excluded and counted.

Part A  ClinTox held-out test: approved (FDA_APPROVED=1, CT_TOX=0) vs failed
        clinical trials for toxicity (CT_TOX=1); CDS, CDS without the ClinTox
        inputs, and the ClinTox CT_TOX model itself as a reference.
Part B  130 cohort re-scored on current code: approved vs withdrawn; sensitivity
        analyses using C5 (exclude structure mismatches; restrict to drugs with
        a ChEMBL withdrawal record) when c5_compound_table.csv exists.
Part C  time split: descriptive comparison of new (2023+) approvals with the
        established approved drugs of Part B.

Output: c1_summary.json, c1_tables.csv
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
import os
# C1_CORRECTED=1: Part B reads the cohort re-scored on verified structures (C5c).
SUF = "_corrected" if os.environ.get("C1_CORRECTED") == "1" else ""
C5 = HERE.parent / "C5_cohorts" / "c5_compound_table.csv"
DIMS = ["cds_drug_likeness", "cds_metabolic_stability", "cds_safety_profile",
        "cds_permeability", "cds_physicochemical"]
rng = np.random.default_rng(42)
table = []


def compare(good, bad, label, metric):
    g = pd.to_numeric(good, errors="coerce").dropna().values
    b = pd.to_numeric(bad, errors="coerce").dropna().values
    if len(g) < 3 or len(b) < 3:
        return {"comparison": label, "metric": metric, "n_good": len(g), "n_bad": len(b)}
    y = np.r_[np.ones(len(g)), np.zeros(len(b))]
    s = np.r_[g, b]
    auc = roc_auc_score(y, s)
    boots = []
    for _ in range(2000):
        gi, bi = rng.choice(g, len(g)), rng.choice(b, len(b))
        boots.append(roc_auc_score(y, np.r_[gi, bi]))
    u, p = mannwhitneyu(g, b, alternative="two-sided")
    row = {"comparison": label, "metric": metric, "n_good": len(g), "n_bad": len(b),
           "median_good": float(np.median(g)), "median_bad": float(np.median(b)),
           "iqr_good": [float(np.percentile(g, 25)), float(np.percentile(g, 75))],
           "iqr_bad": [float(np.percentile(b, 25)), float(np.percentile(b, 75))],
           "auroc": float(auc), "auroc_95ci": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
           "mannwhitney_p_two_sided": float(p), "rank_biserial": float(2 * auc - 1)}
    table.append(row)
    return row


def holm(rows):
    ps = [(i, r["mannwhitney_p_two_sided"]) for i, r in enumerate(rows) if "mannwhitney_p_two_sided" in r]
    ps.sort(key=lambda x: x[1])
    m = len(ps)
    running = 0.0
    for k, (i, p) in enumerate(ps):
        running = max(running, min(1.0, (m - k) * p))
        rows[i]["p_holm_across_dimensions"] = running
    return rows


summary = {}

# ------------------------------------------------------------------ Part A
fa = HERE / "c1_clintox_test.csv"
if fa.exists():
    a = pd.read_csv(fa)
    a["gated"] = a["cds_score"].isna()
    good = a[(a.label_fda_approved == 1) & (a.label_ct_tox == 0) & ~a.gated]
    bad = a[(a.label_ct_tox == 1) & ~a.gated]
    part = {"n_test": len(a), "n_cds_withheld_or_failed": int(a.gated.sum()),
            "n_approved": len(good), "n_failed_tox": len(bad)}
    part["cds"] = compare(good.cds_score, bad.cds_score, "A approved vs failed-tox", "cds")
    part["cds_no_clintox"] = compare(good.cds_no_clintox, bad.cds_no_clintox,
                                     "A approved vs failed-tox", "cds_no_clintox")
    part["reference_clintox_model_ct_tox"] = compare(
        1 - good.clintox_ct_tox, 1 - bad.clintox_ct_tox, "A approved vs failed-tox",
        "1 - clintox_ct_tox (the model trained on this endpoint)")
    part["dimensions"] = holm([compare(good[d], bad[d], "A approved vs failed-tox", d) for d in DIMS])
    part["safety_no_clintox"] = compare(good.cds_safety_no_clintox, bad.cds_safety_no_clintox,
                                        "A approved vs failed-tox", "cds_safety_no_clintox")
    summary["A_clintox_test"] = part

# ------------------------------------------------------------------ Part B
fb = HERE / f"c1_cds130{SUF}.csv"
if fb.exists():
    b = pd.read_csv(fb)
    b["gated"] = b["cds_score"].isna()
    part = {"n": len(b), "n_cds_withheld_or_failed": int(b.gated.sum()),
            "withheld": b[b.gated][["name", "group"]].to_dict(orient="records")}
    ok = b[~b.gated]
    ap, wd = ok[ok.group == "approved"], ok[ok.group == "withdrawn"]
    part["cds"] = compare(ap.cds_score, wd.cds_score, "B approved vs withdrawn", "cds")
    part["dimensions"] = holm([compare(ap[d], wd[d], "B approved vs withdrawn", d) for d in DIMS])
    if C5.exists():
        c5 = pd.read_csv(C5, encoding="utf-8-sig")
        okm = ok.merge(c5[["name", "structure_check", "chembl_withdrawn", "withdrawn_first_year",
                           "withdrawn_classes"]], on="name", how="left")
        clean = okm[okm.structure_check == "match"]
        part["sensitivity_structure_verified"] = {
            "n_excluded": int((okm.structure_check != "match").sum()),
            "excluded": okm[okm.structure_check != "match"][["name", "structure_check"]].to_dict(orient="records"),
            "cds": compare(clean[clean.group == "approved"].cds_score,
                           clean[clean.group == "withdrawn"].cds_score,
                           "B approved vs withdrawn, structure-verified", "cds"),
        }
        wd_rec = okm[(okm.group == "withdrawn") & (okm.chembl_withdrawn == True)]  # noqa: E712
        part["sensitivity_chembl_withdrawal_record"] = {
            "n_withdrawn_with_record": len(wd_rec),
            "n_withdrawn_without_record": int(((okm.group == "withdrawn") & (okm.chembl_withdrawn != True)).sum()),  # noqa: E712
            "cds": compare(okm[okm.group == "approved"].cds_score, wd_rec.cds_score,
                           "B approved vs withdrawn (ChEMBL withdrawal record)", "cds"),
        }
    summary["B_cds130"] = part

# ------------------------------------------------------------------ Part C
fc = HERE / "c1c_time_split.csv"
if fc.exists() and fb.exists():
    c = pd.read_csv(fc, encoding="utf-8-sig")
    est = pd.read_csv(fb)
    est = est[(est.group == "approved") & est.cds_score.notna()]
    cn = c[c.cds_score.notna()]
    summary["C_time_split"] = {
        "n_candidates_novel": len(c), "n_scored": len(cn),
        "n_withheld_by_domain_gate": int(c.cds_score.isna().sum()),
        "first_approval_years": c.first_approval.value_counts().sort_index().to_dict(),
        "max_tanimoto_to_training_median": float(c.max_tanimoto_to_training.median()),
        "cds_new_median_iqr": [float(cn.cds_score.median()), float(cn.cds_score.quantile(.25)),
                               float(cn.cds_score.quantile(.75))],
        "cds_established_median_iqr": [float(est.cds_score.median()), float(est.cds_score.quantile(.25)),
                                       float(est.cds_score.quantile(.75))],
        "cds_category_new": cn.cds_category.value_counts().to_dict(),
        "pri_category_new": c.pri_category.value_counts(dropna=False).to_dict(),
        "ad_status_new": c.ad_status.value_counts(dropna=False).to_dict(),
        "mannwhitney_new_vs_established_p": float(mannwhitneyu(cn.cds_score, est.cds_score).pvalue),
    }

pd.DataFrame(table).to_csv(HERE / f"c1_tables{SUF}.csv", index=False)
json.dump(summary, open(HERE / f"c1_summary{SUF}.json", "w"), indent=2, default=str)
print(json.dumps(summary, indent=1, default=str)[:6000])
