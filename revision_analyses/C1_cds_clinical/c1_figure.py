"""Figure 4 of the revised manuscript: CDS on structure-verified cohorts.

Panels: (A) dimension profile for three drugs, (B) approved vs withdrawn,
(C) recently approved drugs vs established approved drugs.
Writes ../../figures/fig4_cds_dimensions.pdf; the previous version is kept
here as fig4_cds_dimensions_ORIGINAL.pdf.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent.parent / "figures" / "fig4_cds_dimensions.pdf"
backup = HERE / "fig4_cds_dimensions_ORIGINAL.pdf"
if FIG.exists() and not backup.exists():
    shutil.copy(FIG, backup)

d = pd.read_csv(HERE / "c1_cds130_corrected.csv")
t = pd.read_csv(HERE / "c1c_time_split.csv", encoding="utf-8-sig")
DIMS = ["cds_drug_likeness", "cds_metabolic_stability", "cds_safety_profile",
        "cds_permeability", "cds_physicochemical"]
LAB = ["Drug-\nlikeness", "CYP metabolic\nliability", "Safety\nprofile",
       "Permeability\nand distribution", "Physico-\nchemical"]

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig = plt.figure(figsize=(10.5, 3.6))

# A: radar
ax = fig.add_subplot(1, 3, 1, polar=True)
ang = np.linspace(0, 2 * np.pi, len(DIMS), endpoint=False).tolist()
ang += ang[:1]
for name, col in [("Aspirin", "#2166ac"), ("Simvastatin", "#f4a582"), ("Troglitazone", "#b2182b")]:
    row = d[d.name == name]
    if row.empty:
        continue
    v = row[DIMS].values[0].astype(float).tolist()
    v += v[:1]
    ax.plot(ang, v, color=col, lw=1.4, label=f"{name} ({row.cds_score.values[0]:.1f})")
    ax.fill(ang, v, color=col, alpha=0.08)
ax.set_xticks(ang[:-1])
ax.set_xticklabels(LAB, fontsize=6)
ax.set_ylim(0, 100)
ax.set_yticks([25, 50, 75, 100])
ax.tick_params(axis="y", labelsize=6)
ax.legend(fontsize=6, loc="upper right", bbox_to_anchor=(1.28, 1.16))
ax.set_title("A  Dimension profile", loc="left", fontsize=9, pad=14)

# B: approved vs withdrawn
ax = fig.add_subplot(1, 3, 2)
ap = d[(d.group == "approved") & d.cds_score.notna()].cds_score
wd = d[(d.group == "withdrawn") & d.cds_score.notna()].cds_score
bp = ax.boxplot([ap, wd], labels=[f"Approved\n(n = {len(ap)})", f"Withdrawn\n(n = {len(wd)})"],
                widths=0.55, patch_artist=True, showfliers=False)
for patch, col in zip(bp["boxes"], ["#2166ac", "#b2182b"]):
    patch.set_facecolor(col)
    patch.set_alpha(0.25)
for i, v in enumerate([ap, wd], start=1):
    ax.scatter(np.random.default_rng(0).normal(i, 0.05, len(v)), v, s=5, color="k", alpha=0.35, zorder=3)
ax.set_ylabel("Clinical Developability Score")
ax.set_ylim(0, 100)
ax.annotate("AUROC 0.548, $p$ = 0.38", (0.5, 0.95), xycoords="axes fraction",
            ha="center", fontsize=7.5)
ax.set_title("B  Approved versus withdrawn", loc="left", fontsize=9)

# C: recent approvals vs established
ax = fig.add_subplot(1, 3, 3)
new = t[t.cds_score.notna()].cds_score
ax.hist([ap, new], bins=np.arange(0, 101, 10), color=["#2166ac", "#1b7837"],
        alpha=0.75, label=[f"Approved, established (n = {len(ap)})", f"Approved 2023+ (n = {len(new)})"])
ax.axvline(60, ls="--", lw=0.9, color="k")
ax.annotate("Good band\nboundary", (60, ax.get_ylim()[1] * 0.78), fontsize=6.5,
            ha="right", xytext=(-4, 0), textcoords="offset points")
ax.set_xlabel("Clinical Developability Score")
ax.set_ylabel("Compounds")
ax.legend(fontsize=6.5, loc="upper left")
ax.set_title("C  Recent approvals score lower", loc="left", fontsize=9)

fig.tight_layout()
fig.savefig(FIG)
print("wrote", FIG)
