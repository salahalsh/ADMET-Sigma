"""Figure 3 of the revised manuscript: PRI on the held-out TOX21 test set.

Reads c2_summary.json, c2_pri_bins.csv, c2_risk_coverage.csv (this folder).
Writes ../../figures/fig3_pri_components.pdf (the previous figure, built from
the pre-fix PRI, is kept as fig3_pri_components_ORIGINAL.pdf in this folder).
"""
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG = HERE.parent.parent / "figures" / "fig3_pri_components.pdf"
backup = HERE / "fig3_pri_components_ORIGINAL.pdf"
if FIG.exists() and not backup.exists():
    shutil.copy(FIG, backup)

s = json.load(open(HERE / "c2_summary.json"))
bins = pd.read_csv(HERE / "c2_pri_bins.csv")
rc = pd.read_csv(HERE / "c2_risk_coverage.csv")

plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))

# A: AUROC for separating correct from incorrect calls (within task)
names = {"pri": "PRI", "ensemble": "Ensemble\nagreement", "confidence": "Model\nconfidence",
         "ad": "Applicability\ndomain", "conformal": "Conformal\nset"}
rows = [r for r in s["signal_auroc_for_correctness"]]
rows.sort(key=lambda r: -r["auroc_within_task"])
x = range(len(rows))
vals = [r["auroc_within_task"] for r in rows]
lo = [r["auroc_within_task"] - r["auroc_within_task_95ci"][0] for r in rows]
hi = [r["auroc_within_task_95ci"][1] - r["auroc_within_task"] for r in rows]
colors = ["#1b7837" if r["signal"] == "pri" else "#9e9e9e" for r in rows]
ax[0].bar(x, vals, yerr=[lo, hi], color=colors, capsize=3)
ax[0].axhline(0.5, ls="--", lw=0.8, color="k")
ax[0].set_xticks(list(x))
ax[0].set_xticklabels([names[r["signal"]] for r in rows], fontsize=7, rotation=30, ha="right")
ax[0].set_ylim(0.45, 0.9)
ax[0].set_ylabel("AUROC, correct vs incorrect call")
ax[0].set_title("A  Ranking predictions by correctness", loc="left", fontsize=9)

# B: PRI tertiles
order = ["low", "mid", "high"]
b = bins.set_index("pri_tertile_within_task").loc[order]
ax[1].plot(order, b["accuracy"], "o-", label="Accuracy", color="#1b7837")
ax[1].plot(order, b["balanced_accuracy_mean_over_tasks"], "s-", label="Balanced accuracy", color="#762a83")
for i, n in enumerate(b["n_positive"]):
    # Anchor below whichever of the two lines is lower at this tertile, not
    # always the balanced-accuracy line: at "low" the two lines sit only
    # 0.05 apart with accuracy BELOW balanced accuracy, so a fixed offset
    # from the balanced-accuracy point alone put the label through the
    # accuracy marker.
    y_anchor = min(b["accuracy"].iloc[i], b["balanced_accuracy_mean_over_tasks"].iloc[i])
    ax[1].annotate(f"{int(n)} positives", (i, y_anchor),
                   textcoords="offset points", xytext=(0, -14), ha="center", fontsize=7)
ax[1].set_ylim(0.45, 0.95)
ax[1].set_xlabel("PRI tertile (within task)")
ax[1].legend(fontsize=7, loc="upper left")
ax[1].set_title("B  Predictions grouped by PRI", loc="left", fontsize=9)

# C: risk-coverage, balanced accuracy
for sig, col, lab in [("pri", "#1b7837", "Ranked by PRI"), ("confidence", "#9e9e9e", "Ranked by model confidence")]:
    d = rc[rc.ranked_by == sig].sort_values("coverage")
    ax[2].plot(d["coverage"] * 100, d["balanced_accuracy_mean_over_tasks"], "o-", color=col, label=lab)
ax[2].invert_xaxis()
ax[2].set_xlabel("Predictions retained (%)")
ax[2].set_ylabel("Balanced accuracy")
ax[2].legend(fontsize=7, loc="upper left")
ax[2].set_title("C  Keeping only top-ranked predictions", loc="left", fontsize=9)

fig.tight_layout()
fig.savefig(FIG)
print("wrote", FIG)
