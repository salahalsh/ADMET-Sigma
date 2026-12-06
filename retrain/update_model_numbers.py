"""Propagate the retrained models' metrics into the manuscript.

Rebuilds Table 2 wholesale from metadata.json and rewrites every sentence that
quotes a model-derived number. Each target is matched as an exact string, so a
changed phrasing fails loudly rather than silently leaving a stale value.

  python update_model_numbers.py           # report what would change
  python update_model_numbers.py --apply
"""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REV = HERE.parent
MODELS = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x\trained_models")

PRETTY = {"NR-AR": "Androgen receptor", "NR-AR-LBD": "AR ligand binding",
          "NR-AhR": "Aryl hydrocarbon R.", "NR-Aromatase": "Aromatase",
          "NR-ER": "Estrogen receptor", "NR-ER-LBD": "ER ligand binding",
          "NR-PPAR-gamma": "PPAR$\\gamma$ agonism", "SR-ARE": "Antioxidant resp.",
          "SR-ATAD5": "ATPase family 5", "SR-HSE": "Heat shock element",
          "SR-MMP": "Mito.\\ membrane pot.", "SR-p53": "p53 pathway",
          "FDA_APPROVED": "Approval status", "CT_TOX": "Clinical toxicity"}
LABEL = {"NR-PPAR-gamma": "NR-PPAR-$\\gamma$", "FDA_APPROVED": "FDA\\_APPROVED",
         "CT_TOX": "CT\\_TOX"}


def load(name):
    return json.load(open(MODELS / name / "metadata.json", encoding="utf-8"))


def rows(meta, dataset):
    out = []
    m = meta["metrics"]["per_task"]
    for t in meta["tasks"]:
        v = m[t]
        out.append(f"    {dataset} & {LABEL.get(t, t)} & {PRETTY.get(t, t)} & "
                   f"{v['auc_roc']:.3f} & {v['balanced_accuracy']:.3f} & "
                   f"{v['sensitivity']:.3f} & {v['specificity']:.3f} \\\\")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    tox, clin = load("tox21"), load("clintox")
    for m, n in ((tox, "tox21"), (clin, "clintox")):
        m["metrics"] = json.load(open(MODELS / n / "metrics.json", encoding="utf-8"))

    def mean(meta, key):
        vals = [meta["metrics"]["per_task"][t][key] for t in meta["tasks"]]
        return sum(vals) / len(vals)

    T_AUC, C_AUC = tox["auc_roc"], clin["auc_roc"]
    T_BAL, C_BAL = mean(tox, "balanced_accuracy"), mean(clin, "balanced_accuracy")
    T_SENS, T_SPEC = mean(tox, "sensitivity"), mean(tox, "specificity")
    C_SENS, C_SPEC = mean(clin, "sensitivity"), mean(clin, "specificity")
    aucs = [tox["metrics"]["per_task"][t]["auc_roc"] for t in tox["tasks"]]
    ppar = tox["metrics"]["per_task"].get("NR-PPAR-gamma", {})
    ct = clin["metrics"]["per_task"].get("CT_TOX", {})
    fda = clin["metrics"]["per_task"].get("FDA_APPROVED", {})

    # balanced_accuracy_at_0.5 only exists in the retrained metadata; a dry run
    # against the previous deposit must still work.
    half_mean = tox.get("balanced_accuracy_at_0.5")
    print(f"TOX21  mean AUC {T_AUC:.3f}  bal.acc {T_BAL:.3f} "
          f"(at 0.5: {half_mean if half_mean is None else f'{half_mean:.3f}'})"
          f"  range {min(aucs):.3f}-{max(aucs):.3f}")
    print(f"ClinTox mean AUC {C_AUC:.3f}  bal.acc {C_BAL:.3f}")
    print(f"  CT_TOX thr {clin['optimal_thresholds']['CT_TOX']:.3f} "
          f"bal.acc {ct.get('balanced_accuracy', 0):.3f}")
    print(f"  FDA_APPROVED thr {clin['optimal_thresholds']['FDA_APPROVED']:.3f}")
    print(f"  NR-PPAR-gamma sens {ppar.get('sensitivity', 0):.3f}")

    p = REV / "manuscript.tex"
    s = io.open(p, encoding="utf-8").read()
    edits, missing, broken_claims = [], [], []

    def sub(old, new, label):
        nonlocal s
        if old not in s:
            missing.append((label, old[:90]))
            return
        s = s.replace(old, new)
        edits.append(label)

    # --- Table 2, rebuilt -------------------------------------------------
    m = re.search(r"(\\begin\{tabular\}\{l l l c c c c\}.*?\\toprule.*?\\midrule\n)"
                  r"(.*?)(\n    \\bottomrule)", s, re.S)
    if not m:
        missing.append(("Table 2 body", ""))
    else:
        body = ("\n".join(rows(tox, "TOX21")) + "\n    \\midrule\n"
                f"    \\textbf{{TOX21}} & \\textbf{{Mean}} & \\textbf{{12 tasks}} & "
                f"\\textbf{{{T_AUC:.3f}}} & \\textbf{{{T_BAL:.3f}}} & "
                f"\\textbf{{{T_SENS:.3f}}} & \\textbf{{{T_SPEC:.3f}}} \\\\\n    \\midrule\n"
                + "\n".join(rows(clin, "ClinTox")) + "\n    \\midrule\n"
                f"    \\textbf{{ClinTox}} & \\textbf{{Mean}} & \\textbf{{2 tasks}} & "
                f"\\textbf{{{C_AUC:.3f}}} & \\textbf{{{C_BAL:.3f}}} & "
                f"\\textbf{{{C_SENS:.3f}}} & \\textbf{{{C_SPEC:.3f}}} \\\\")
        s = s[:m.start(2)] + body + s[m.end(2):]
        edits.append("Table 2 rebuilt")

    # --- scalar claims ----------------------------------------------------
    t, c = f"{T_AUC:.3f}", f"{C_AUC:.3f}"
    for old, new, lab in [
        (f"curve of 0.710 on TOX21 across 12 tasks and 0.777 on ClinTox",
         f"curve of {t} on TOX21 across 12 tasks and {c} on ClinTox", "abstract"),
        ("TOX21 (12 tasks, AUC-ROC = 0.710) and ClinTox (2 tasks, AUC-ROC = 0.777)",
         f"TOX21 (12 tasks, AUC-ROC = {t}) and ClinTox (2 tasks, AUC-ROC = {c})", "introduction"),
        ("MoleculeNet TOX21 (AUC-ROC = 0.710) and ClinTox (AUC-ROC = 0.777) benchmarks",
         f"MoleculeNet TOX21 (AUC-ROC = {t}) and ClinTox (AUC-ROC = {c}) benchmarks",
         "Figure 1 caption"),
        ("The trained TOX21 ensemble achieved a mean AUC-ROC of 0.710 across 12 tasks on the "
         "scaffold-split test set, and the ClinTox ensemble achieved 0.777 across 2 tasks.",
         f"The trained TOX21 ensemble achieved a mean AUC-ROC of {t} across 12 tasks on the "
         f"scaffold-split test set, and the ClinTox ensemble achieved {c} across 2 tasks.",
         "methods ensemble"),
        ("(TOX21: 12 tasks, mean AUC-ROC = 0.710; ClinTox: 2 tasks, mean AUC-ROC = 0.777)",
         f"(TOX21: 12 tasks, mean AUC-ROC = {t}; ClinTox: 2 tasks, mean AUC-ROC = {c})",
         "validation strategy"),
        ("The TOX21 model achieved a mean AUC-ROC of 0.710 across all 12 assay endpoints",
         f"The TOX21 model achieved a mean AUC-ROC of {t} across all 12 assay endpoints",
         "results TOX21"),
        ("The ClinTox model achieved a mean AUC-ROC of 0.777 on the scaffold-split test set.",
         f"The ClinTox model achieved a mean AUC-ROC of {c} on the scaffold-split test set.",
         "results ClinTox"),
        # States a relation, not just a number: regenerate the relation. The
        # published baselines are RF 0.68-0.72, ADMETlab 0.71-0.82,
        # Chemprop ~0.75.
        ("Our AUC-ROC of 0.710 is comparable to published Random Forest baselines and within "
         "the lower range reported by ADMETlab~3.0, though below Chemprop-based architectures.",
         f"Our AUC-ROC of {T_AUC:.3f} is "
         f"{'comparable to' if T_AUC <= 0.725 else 'above'} published Random Forest baselines and "
         f"{'within' if 0.710 <= T_AUC <= 0.820 else 'outside'} the range reported by "
         f"ADMETlab~3.0, though "
         f"{'below' if T_AUC < 0.747 else 'at or above'} Chemprop-based architectures.",
         "discussion 1"),
        ("The TOX21 AUC-ROC of 0.710 is competitive", f"The TOX21 AUC-ROC of {t} is competitive",
         "discussion 2"),
        (f"mean AUC-ROC = 0.710 (range: 0.617-0.840)",
         f"mean AUC-ROC = {t} (range: {min(aucs):.3f}-{max(aucs):.3f})", "Figure 2 caption A"),
        ("ClinTox endpoints; mean AUC-ROC = 0.777.",
         f"ClinTox endpoints; mean AUC-ROC = {c}.", "Figure 2 caption B"),
        (f"The FDA\\_APPROVED task achieved 0.771, while CT\\_TOX achieved 0.784.",
         f"The FDA\\_APPROVED task achieved {fda.get('auc_roc', 0):.3f}, while CT\\_TOX "
         f"achieved {ct.get('auc_roc', 0):.3f}.", "ClinTox per-task"),
    ]:
        sub(old, new, lab)

    # --- the abstract: PRI/CDS numbers quoted nowhere else, 2-decimal ----
    # These were missed for a full revision pass before being caught by
    # verify_revision.py's literal-presence check, because this script only
    # ever touched TOX21/ClinTox AUC claims. PRI and CDS AUROCs are not
    # computed here (they come from revision_analyses, read by
    # update_model_numbers only after rerun_downstream.sh has produced
    # fresh c2_summary.json / c1_summary_corrected.json), so this block is a
    # guard against leaving the abstract's rounded figures behind a Table 2
    # update: if those two files exist, cross-check the abstract against
    # them explicitly rather than silently leaving old 2-dp numbers in place.
    c2j = REV / "revision_analyses" / "C2_pri_rank" / "c2_summary.json"
    c1j = REV / "revision_analyses" / "C1_cds_clinical" / "c1_summary_corrected.json"
    if c2j.exists() and c1j.exists():
        c2d = json.load(open(c2j, encoding="utf-8"))
        sig = {r["signal"]: r for r in c2d["signal_auroc_for_correctness"]}
        c1d = json.load(open(c1j, encoding="utf-8"))
        pri2, conf2, ens2 = (f"{sig[k]['auroc_within_task']:.2f}"
                            for k in ("pri", "confidence", "ensemble"))
        cds_auroc = f"{c1d['B_cds130']['cds']['auroc']:.3f}"
        cds_p = f"{c1d['B_cds130']['cds']['mannwhitney_p_two_sided']:.2f}"
        m = re.search(r"an area under the curve of (0\.\d\d), ahead of the predicted "
                     r"probability itself \((0\.\d\d)\), although one of its four "
                     r"components, ensemble agreement, performs better alone \((0\.\d\d)\)",
                     s)
        if m and (m.group(1) != pri2 or m.group(2) != conf2 or m.group(3) != ens2):
            sub(f"an area under the curve of {m.group(1)}, ahead of the predicted "
                f"probability itself ({m.group(2)}), although one of its four "
                f"components, ensemble agreement, performs better alone ({m.group(3)})",
                f"an area under the curve of {pri2}, ahead of the predicted "
                f"probability itself ({conf2}), although one of its four "
                f"components, ensemble agreement, performs better alone ({ens2})",
                "abstract PRI/confidence/ensemble")
        m2 = re.search(r"area under the curve (0\.\d+), \$p\$ = (0\.\d+)\)", s)
        if m2 and (m2.group(1) != cds_auroc or m2.group(2) != cds_p):
            sub(f"area under the curve {m2.group(1)}, $p$ = {m2.group(2)})",
                f"area under the curve {cds_auroc}, $p$ = {cds_p})",
                "abstract CDS AUROC/p")
    else:
        print("\n(skipping abstract PRI/CDS cross-check: run rerun_downstream.sh first)")

    # --- claims that need per-task metrics at the 0.5 cut-off -------------
    tmp = HERE / "threshold_metrics.json"
    if not tmp.exists():
        missing.append(("threshold_metrics.json", "run threshold_metrics.py first"))
    else:
        TM = json.load(open(tmp, encoding="utf-8"))
        tx, cx = TM["tox21"], TM["clintox"]
        half, full = tx["mean_balanced_accuracy_at_half"], tx["mean_balanced_accuracy_at_threshold"]
        pg = tx["per_task"].get("NR-PPAR-gamma", {})
        ctx = cx["per_task"].get("CT_TOX", {})
        best, worst = tx["best_task"], tx["worst_task"]

        def tex(t):
            return {"NR-PPAR-gamma": "NR-PPAR-$\\gamma$"}.get(t, t.replace("_", "\\_"))

        # A qualitative claim that has stopped being true must not be papered
        # over with a fresh number.
        for label, cond, claim in [
            ("NR-PPAR-gamma near-zero sensitivity at 0.5",
             pg.get("at_half", {}).get("sensitivity", 1) <= 0.10,
             "the text describes sensitivity at 0.5 as near zero"),
            ("CT_TOX degenerate at 0.5",
             ctx.get("at_half", {}).get("all_one_class", False),
             "CT_TOX is 'a degenerate all-negative classifier' at 0.5"),
        ]:
            if not cond:
                broken_claims.append(label)
                print(f"  CLAIM NO LONGER HOLDS: {label} -- {claim}; "
                      f"the sentence needs rewriting, not renumbering")

        sub("This raised mean balanced accuracy across the 12 TOX21 tasks from 0.547 to 0.704, "
            "and for NR-PPAR-$\\gamma$ raised sensitivity from 0.000 to 0.812.",
            f"This raised mean balanced accuracy across the 12 TOX21 tasks from {half:.3f} to "
            f"{full:.3f}, and for NR-PPAR-$\\gamma$ raised sensitivity from "
            f"{pg['at_half']['sensitivity']:.3f} to {pg['at_threshold']['sensitivity']:.3f}.",
            "threshold gain, Methods")

        sub("becomes discriminative at the optimised threshold of 0.066 (balanced accuracy 0.855)",
            f"becomes discriminative at the optimised threshold of {ctx['threshold']:.3f} "
            f"(balanced accuracy {ctx['at_threshold']['balanced_accuracy']:.3f})",
            "CT_TOX threshold, Methods")

        sub("improving mean balanced accuracy from 0.547 (default 0.5 threshold) to 0.704",
            f"improving mean balanced accuracy from {half:.3f} (default 0.5 threshold) "
            f"to {full:.3f}", "threshold gain, Results")

        sub("where sensitivity increased from 0.000 to 0.812.",
            f"where sensitivity increased from {pg['at_half']['sensitivity']:.3f} to "
            f"{pg['at_threshold']['sensitivity']:.3f}.", "PPAR sensitivity, Results")

        sub("NR-AR-LBD yielded the highest AUC-ROC (0.840), while NR-ER-LBD exhibited the "
            "lowest performance (0.617)",
            f"{tex(best['task'])} yielded the highest AUC-ROC ({best['auc']:.3f}), while "
            f"{tex(worst['task'])} exhibited the lowest performance ({worst['auc']:.3f})",
            "best/worst task, Results")

        sub("yielding thresholds of 0.956 (FDA\\_APPROVED) and 0.066 (CT\\_TOX)",
            f"yielding thresholds of {cx['per_task']['FDA_APPROVED']['threshold']:.3f} "
            f"(FDA\\_APPROVED) and {ctx['threshold']:.3f} (CT\\_TOX)",
            "ClinTox thresholds")

        sub("to a discriminating model (balanced accuracy = 0.855, sensitivity = 1.000, "
            "specificity = 0.709)",
            f"to a discriminating model (balanced accuracy = "
            f"{ctx['at_threshold']['balanced_accuracy']:.3f}, sensitivity = "
            f"{ctx['at_threshold']['sensitivity']:.3f}, specificity = "
            f"{ctx['at_threshold']['specificity']:.3f})",
            "CT_TOX operating point")

    # --- supplementary Table S7 and its prose ----------------------------
    sp = REV / "additional_file_1.tex"
    s2 = io.open(sp, encoding="utf-8").read()
    s2_edits = []

    def sub2(old, new, label):
        nonlocal s2
        if old not in s2:
            missing.append((f"S: {label}", old[:90]))
            return
        s2 = s2.replace(old, new)
        s2_edits.append(label)

    # The per-task column of Table S7, rebuilt row by row so the surrounding
    # published-benchmark columns are untouched.
    s7_label = {"NR-PPAR-gamma": "NR-PPAR-$\\gamma$"}
    widths = {"NR-AR": 11, "NR-AR-LBD": 11, "NR-AhR": 11, "NR-Aromatase": 12,
              "NR-ER": 11, "NR-ER-LBD": 11, "NR-PPAR-gamma": 16, "SR-ARE": 11,
              "SR-ATAD5": 11, "SR-HSE": 11, "SR-MMP": 11, "SR-p53": 11}
    old_s7 = {"NR-AR": "0.696", "NR-AR-LBD": "0.840", "NR-AhR": "0.792",
              "NR-Aromatase": "0.651", "NR-ER": "0.623", "NR-ER-LBD": "0.617",
              "NR-PPAR-gamma": "0.734", "SR-ARE": "0.619", "SR-ATAD5": "0.720",
              "SR-HSE": "0.720", "SR-MMP": "0.779", "SR-p53": "0.732"}
    for t in tox["tasks"]:
        lab = s7_label.get(t, t)
        new_auc = tox["metrics"]["per_task"][t]["auc_roc"]
        sub2(f"{lab:<{widths[t]}} & {old_s7[t]} & - & - & - & - \\\\",
             f"{lab:<{widths[t]}} & {new_auc:.3f} & - & - & - & - \\\\",
             f"Table S7 {t}")

    sub2("\\textbf{Mean AUC-ROC} & \\textbf{0.710} &",
         f"\\textbf{{Mean AUC-ROC}} & \\textbf{{{T_AUC:.3f}}} &", "Table S7 mean")

    # The comparison sentence states a relation, so regenerate the relation
    # rather than only the number: 'comparable to' stops being true if the
    # new mean clears the MolNet RF baseline.
    rel = ("comparable to" if abs(T_AUC - 0.690) <= 0.015
           else ("above" if T_AUC > 0.690 else "below"))
    chemprop = ("below" if T_AUC < 0.747 else "at or above")
    within = (0.710 <= T_AUC <= 0.820)
    sub2("Our mean AUC-ROC (0.710) is comparable to the MolNet RF baseline (0.690) and within the\n"
         "ADMETlab 3.0 range, though below message-passing neural network architectures\n"
         "such as Chemprop (0.747).",
         f"Our mean AUC-ROC ({T_AUC:.3f}) is {rel} the MolNet RF baseline (0.690) and "
         f"{'within' if within else 'outside'} the\n"
         f"ADMETlab 3.0 range, though {chemprop} message-passing neural network architectures\n"
         f"such as Chemprop (0.747).", "Table S7 prose")

    sub2("TOX21 mean AUC = 0.710; ClinTox mean AUC = 0.777 (Table~2, main text)",
         f"TOX21 mean AUC = {T_AUC:.3f}; ClinTox mean AUC = {C_AUC:.3f} "
         f"(Table~2, main text)", "supplementary provenance line")

    print(f"\n{len(edits)} edits ready in manuscript.tex")
    for e in edits:
        print("   ", e)
    print(f"{len(s2_edits)} edits ready in additional_file_1.tex")
    for e in s2_edits:
        print("   ", e)
    if missing:
        print(f"\n{len(missing)} targets NOT FOUND (phrasing changed?):")
        for lab, frag in missing:
            print(f"    {lab}: {frag}")

    # Checking that each target existed does not prove no stale value
    # survived elsewhere, which is the failure that would actually reach a
    # reader. Scan the result for the old numbers, allowing only the places
    # where the same digits legitimately mean something else.
    ALLOWED = {
        # ESOL regression coefficient, not a threshold.
        "0.066": ["0.066 \\cdot \\text{NRotB}", "0.066 $\\cdot$ NRotB", "+ 0.066"],
        # A PRI confidence-interval bound, not the balanced accuracy.
        "0.704": ["0.704-0.741", "0.704--0.741"],
        # The PRI ensemble component's mean over the 38 reference drugs,
        # not the FDA_APPROVED decision threshold.
        "0.956": ["ensemble (0.956"],
        # The CDS-130 approved-vs-withdrawn AUROC coincides with the OLD
        # TOX21 balanced-accuracy-at-0.5 figure after this retrain; it is a
        # different, legitimately unchanged-by-coincidence quantity. Three
        # independent occurrences, all the CDS-130 AUROC: the abstract, the
        # Results sentence, and the Figure 4 caption.
        "0.547": ["area under the curve 0.547, $p$ = 0.39",
                  "AUROC 0.547, Mann-Whitney $p$ = 0.39",
                  "AUROC 0.547, two-sided Mann-Whitney $p$ = 0.39"],
    }
    # Table 2 is regenerated wholesale, so any of these digits inside one of
    # its data rows is a fresh value that merely collides with an old one
    # (NR-AhR's new specificity is 0.812, the old PPAR sensitivity).
    table_row = re.compile(r"^\s*(?:\\textbf\{)?(?:TOX21|ClinTox)\}? &")

    stale = []
    for old in ("0.710", "0.777", "0.547", "0.812", "0.617-0.840",
                "0.771", "0.784", "0.066", "0.956", "0.704"):
        if old in (f"{T_AUC:.3f}", f"{C_AUC:.3f}"):
            continue  # a new value that happens to equal an old one
        for line_no, line in enumerate(s.split("\n"), 1):
            if old not in line or table_row.match(line):
                continue
            if any(ctx in line for ctx in ALLOWED.get(old, [])):
                continue
            stale.append((old, line_no, line.strip()[:110]))

    # 0.710/0.777/0.547/0.812 have no other legitimate meaning, so a survivor
    # in the supplementary is stale. 0.617 and 0.066 are NOT scanned there:
    # they also appear as a PRI rank correlation and a permeability weight.
    for old in ("0.710", "0.777", "0.547", "0.812"):
        if old in (f"{T_AUC:.3f}", f"{C_AUC:.3f}"):
            continue
        for line_no, line in enumerate(s2.split("\n"), 1):
            # 0.710-0.820 is ADMETlab 3.0's published range in the benchmark
            # table, a literature value that does not change with our models.
            if old in line and "0.710-0.820" not in line:
                stale.append((f"S:{old}", line_no, line.strip()[:110]))

    # Printed here, after both files have been scanned: an earlier version
    # reported the count before the supplementary scan had appended to it, so
    # a surviving value in the supplement was counted but never shown.
    if stale:
        print(f"\n{len(stale)} OLD VALUES STILL PRESENT "
              f"('S:' prefix = additional_file_1.tex):")
        for old, ln, txt in stale[:25]:
            print(f"    {old} at line {ln}: {txt}")

    # These numbers are quoted outside the two files handled here.
    others = [q for q in ("response-to-reviewers.tex", "cover-letter.tex",
                          "table_S15.tex")
              if (REV / q).exists()]
    hits = []
    for q in others:
        txt = io.open(REV / q, encoding="utf-8").read()
        for old in ("0.710", "0.777", "0.547", "0.812"):
            if old in txt:
                hits.append(f"{q}: {old}")
    if hits:
        print(f"\nold values in other files (edit these by hand): {hits}")

    if a.apply and not missing:
        io.open(p, "w", encoding="utf-8", newline="\n").write(s)
        io.open(sp, "w", encoding="utf-8", newline="\n").write(s2)
        print("\nmanuscript.tex and additional_file_1.tex updated"
              + ("  -- but resolve the stale values listed above" if stale else ""))
    elif a.apply:
        print("\nnot written: resolve the missing targets first")
    else:
        print("\ndry run; pass --apply to write")

    # Exit non-zero on anything unresolved. This runs inside the build chain,
    # which would otherwise go on to produce PDFs and a .docx from a
    # manuscript still carrying a stale number.
    if missing or stale or broken_claims:
        print(f"\nUNRESOLVED: {len(missing)} missing target(s), "
              f"{len(stale)} stale value(s), "
              f"{len(broken_claims)} claim(s) no longer true")
        sys.exit(1)


if __name__ == "__main__":
    main()
