"""Rebuild Figure 6: the simvastatin case study, from current output.

Replaces a figure that carried pre-correction values, a literal
"[Structure placeholder]", radar axes that were not the CDS dimensions, and
pathway identifiers outside the curated set. Source: simvastatin_profile.json,
computed on the PubChem-verified structure (C25H38O5).
"""
import io
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Draw  # noqa: E402
from rdkit.Chem.Draw import rdMolDraw2D  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent.parent / "figures" / "fig6_simvastatin.pdf"
backup = HERE / "fig6_simvastatin_ORIGINAL.pdf"
if FIG.exists() and not backup.exists():
    shutil.copy(FIG, backup)

d = json.load(open(HERE / "simvastatin_profile.json", encoding="utf-8"))
plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(11.0, 6.2))
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.30)

# ---- A: structure and descriptors ------------------------------------
ax = fig.add_subplot(gs[0, 0])
mol = Chem.MolFromSmiles(d["_smiles_used"])
drawer = rdMolDraw2D.MolDraw2DCairo(520, 330)
opts = drawer.drawOptions()
opts.bondLineWidth = 2
rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
drawer.FinishDrawing()
png = HERE / "_simvastatin_structure.png"
png.write_bytes(drawer.GetDrawingText())
ax.imshow(plt.imread(png))
ax.axis("off")
ax.set_title("A  Structure and descriptors", loc="left", fontsize=9)
ax.text(0.5, -0.07,
        f"C$_{{25}}$H$_{{38}}$O$_{{5}}$   MW {d['molecular_weight']:.1f}   "
        f"LogP {d['logp']:.2f}   TPSA {d['tpsa']:.1f} $\\AA^2$\n"
        f"HBD {d['hbd']}   HBA {d['hba']}   rotatable bonds {d['rotatable_bonds']}   "
        f"Ro5 violations {d['lipinski_violations']}",
        transform=ax.transAxes, ha="center", va="top", fontsize=7.5)

# ---- B: PRI components ------------------------------------------------
ax = fig.add_subplot(gs[0, 1])
comp = [("Applicability\ndomain", d["pri_ad_component"], 0.30),
        ("Ensemble\nagreement", d["pri_ensemble_component"], 0.25),
        ("Conformal\nset", d["pri_conformal_component"], 0.20),
        ("Model\nperformance", d["pri_performance_component"], 0.25)]
xs = np.arange(len(comp))
bars = ax.bar(xs, [c[1] for c in comp], color="#4a7ebb", width=0.62)
for x, (lab, v, w) in zip(xs, comp):
    ax.text(x, v + 0.025, f"{v:.2f}", ha="center", fontsize=7.5)
    ax.text(x, 0.03, f"w {w:.2f}", ha="center", fontsize=6.5, color="white")
ax.axhline(d["pri_score"], ls="--", lw=1.1, color="#b2182b")
ax.text(0.02, d["pri_score"] - 0.075, f"composite PRI = {d['pri_score']:.3f} ({d['pri_category']})",
        ha="left", fontsize=7.5, color="#b2182b")
ax.set_xticks(xs)
ax.set_xticklabels([c[0] for c in comp], fontsize=7)
ax.set_ylim(0, 1.08)
ax.set_ylabel("Component score")
ax.set_title("B  Prediction Reliability Index", loc="left", fontsize=9)

# ---- C: CDS dimensions ------------------------------------------------
ax = fig.add_subplot(gs[0, 2], polar=True)
dims = [("Drug-\nlikeness", d["cds_drug_likeness"]),
        ("CYP metabolic\nliability", d["cds_metabolic_stability"]),
        ("Safety\nprofile", d["cds_safety_profile"]),
        ("Permeability and\ndistribution", d["cds_permeability"]),
        ("Physico-\nchemical", d["cds_physicochemical"])]
ang = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
vals = [v for _, v in dims]
ax.plot(ang + ang[:1], vals + vals[:1], color="#b2182b", lw=1.6)
ax.fill(ang + ang[:1], vals + vals[:1], color="#b2182b", alpha=0.12)
ax.set_xticks(ang)
ax.set_xticklabels([n for n, _ in dims], fontsize=6.5)
ax.set_ylim(0, 100)
ax.set_yticks([25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=6)
ax.set_title(f"C  Developability profile (composite {d['cds_score']:.1f}, {d['cds_category']})",
             loc="left", fontsize=9, pad=16)

# ---- D: CYP inhibition ------------------------------------------------
ax = fig.add_subplot(gs[1, 0])
cyps = [(d[f"ddi_cyp{i}_enzyme"], d[f"ddi_cyp{i}_prob"], d[f"ddi_cyp{i}_strength"])
        for i in (1, 2, 3) if f"ddi_cyp{i}_enzyme" in d]
xs = np.arange(len(cyps))
colour = {"strong": "#b2182b", "moderate": "#ef8a62", "weak": "#fddbc7", "unlikely": "#d9d9d9"}
ax.bar(xs, [c[1] for c in cyps], color=[colour.get(c[2], "#d9d9d9") for c in cyps],
       edgecolor="#555", width=0.6)
for x, (enz, p, s) in zip(xs, cyps):
    ax.text(x, p + 0.02, f"{p:.2f}\n{s}", ha="center", fontsize=6.8)
ax.axhline(0.30, ls=":", lw=0.9, color="k")
# Raised clear of both the two-line bar labels just below it (top ~0.35) and
# CYP3A4's own label above (bottom ~0.47): the previous y=0.33 sat inside
# the low bars' "p / strength" labels and the two overlapped illegibly.
ax.text(len(cyps) - 0.45, 0.40, "weak-inhibitor cut-off", ha="right", fontsize=6.3, color="#444")
ax.set_xticks(xs)
ax.set_xticklabels([c[0] for c in cyps], fontsize=7.5)
ax.set_ylim(0, 1.0)
ax.set_ylabel("Predicted inhibition probability")
ax.set_title(f"D  CYP inhibition flags (risk {d['ddi_risk_category']}, "
             f"score {d['ddi_risk_score']:.1f})", loc="left", fontsize=9)

# ---- E: AOP annotation ------------------------------------------------
ax = fig.add_subplot(gs[1, 1:])
aops = [(d[f"aop_{i}_id"], d[f"aop_{i}_outcome"], d[f"aop_{i}_confidence"], d[f"aop_{i}_organ"])
        for i in range(1, 9) if f"aop_{i}_id" in d]
ys = np.arange(len(aops))[::-1]
ax.barh(ys, [a[2] for a in aops], color="#92c5de", edgecolor="#555", height=0.6)
for y, (aid, out, conf, organ) in zip(ys, aops):
    ax.text(conf + 0.012, y, f"{conf:.2f}", va="center", fontsize=7)
    ax.text(0.012, y, f"{aid}  {out}", va="center", fontsize=7, color="#222")
ax.set_yticks([])
ax.set_xlim(0, 1.0)
ax.set_xlabel("Ordinal confidence (not a probability)")
ax.set_title(f"E  Adverse outcome pathway annotation "
             f"({d['aop_n_triggered']} pathways triggered; organs: {d['aop_organs_at_risk']})",
             loc="left", fontsize=9)

fig.savefig(FIG, bbox_inches="tight")
print("wrote", FIG)
print(f"  PRI {d['pri_score']:.3f}  CDS {d['cds_score']}  BCS {d['bcs_class']}  "
      f"AOPs {[a[0] for a in aops]}")
