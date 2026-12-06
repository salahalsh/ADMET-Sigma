"""Rebuild Figure 5: biopharmaceutics classification on the verified cohort.

The previous figure plotted 11 drugs in positions matching neither the model's
predictions nor the cohort's own experimental labels, and drew its thresholds
at 0.5 mg/mL and 50% absorbed rather than the method's log S = -4.0 and
permeability score 0.80. This version plots all 95 structure-verified cohort
drugs in the space the classifier actually uses, with the real cut-offs, and
marks which are classified correctly.
"""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent.parent / "figures" / "fig5_bcs_classification.pdf"
backup = HERE / "fig5_bcs_classification_ORIGINAL.pdf"
if FIG.exists() and not backup.exists():
    shutil.copy(FIG, backup)

d = pd.read_csv(HERE / "c3_bcs_per_drug_corrected.csv")
sweep = pd.read_csv(HERE / "c3_threshold_sweep_corrected.csv")
SOL, PERM = -4.0, 0.80

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(11.2, 3.9))

# ---- A: the classifier's own decision space --------------------------
a = ax[0]
colour = {"I": "#1b7837", "II": "#2166ac", "III": "#d6604d", "IV": "#8073ac"}
for cls, g in d.groupby("experimental"):
    right = g[g.correct == 1]
    wrong = g[g.correct == 0]
    a.scatter(right.logS, right.perm_score, s=26, c=colour[cls], edgecolor="none",
              label=f"Class {cls} (n = {len(g)})")
    a.scatter(wrong.logS, wrong.perm_score, s=30, facecolors="none",
              edgecolors=colour[cls], linewidths=1.1)
a.axvline(SOL, ls="--", lw=1.0, color="k")
a.axhline(PERM, ls="--", lw=1.0, color="k")
a.text(SOL + 0.07, 0.03, "log S = -4.0", fontsize=6.6, rotation=90, va="bottom")
a.text(a.get_xlim()[0], PERM + 0.015, " permeability score = 0.80", fontsize=6.6)
a.set_xlabel("Estimated log S (ESOL)")
a.set_ylabel("Composite permeability score")
a.set_ylim(0, 1.04)
a.legend(fontsize=6, loc="lower left", frameon=False, title="experimental class",
         title_fontsize=6.2)
a.set_title("A  Decision space, by experimental class", loc="left", fontsize=9)
a.annotate("open circles: misclassified", (0.98, 0.02), xycoords="axes fraction",
           ha="right", fontsize=6.4, style="italic")

# ---- B: confusion matrix ---------------------------------------------
b = ax[1]
classes = ["I", "II", "III", "IV"]
cm = pd.crosstab(d.experimental, d.predicted).reindex(index=classes, columns=classes).fillna(0)
im = b.imshow(cm.values, cmap="Blues", vmin=0, vmax=cm.values.max())
for i in range(4):
    for j in range(4):
        v = int(cm.values[i, j])
        b.text(j, i, v, ha="center", va="center", fontsize=8,
               color="white" if v > cm.values.max() * 0.6 else "#222")
b.set_xticks(range(4), [f"Class {c}" for c in classes], fontsize=7)
b.set_yticks(range(4), [f"Class {c}" for c in classes], fontsize=7)
b.set_xlabel("Predicted")
b.set_ylabel("Experimental")
acc = (d.correct.sum() / len(d)) * 100
b.set_title(f"B  Confusion matrix ({acc:.1f}% correct, n = {len(d)})", loc="left", fontsize=9)

# ---- C: solubility threshold sweep -----------------------------------
c = ax[2]
c.plot(sweep.solubility_threshold_logS, sweep.accuracy * 100, "o-", color="#1b7837",
       label="Four-class accuracy")
c.plot(sweep.solubility_threshold_logS, sweep.kappa * 100, "s--", color="#762a83",
       label="Cohen's kappa x 100")
c.axvline(SOL, ls="--", lw=1.0, color="k")
c.text(SOL + 0.04, c.get_ylim()[0] + 2, "value in use", fontsize=6.6, rotation=90)
c.set_xlabel("Solubility threshold (log S)")
c.set_ylabel("Percent")
c.legend(fontsize=6.6, frameon=False, loc="lower right")
c.set_title("C  Sensitivity to the solubility cut-off", loc="left", fontsize=9)

fig.tight_layout()
fig.savefig(FIG)
print("wrote", FIG)
print(f"  n={len(d)} accuracy={acc:.1f}% "
      f"misclassified={int((d.correct==0).sum())}")
