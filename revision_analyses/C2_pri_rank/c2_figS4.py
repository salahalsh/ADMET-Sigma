"""Rebuild Supplementary Figure S4: PRI distributions by structural class.

The shipped figure and its caption predate two corrections and contradict the
main text. The caption reports n = 15/10/10/15 with medians 0.51, 0.38, 0.31
and 0.44, while the Results section now reports n = 15/14/9/8 with means
0.795, 0.737, 0.678 and 0.797. The figure was drawn before the evaluation
structures were verified against PubChem (which excluded four compounds and
replaced many others) and before the two constant PRI components were fixed,
and it was never regenerated.

Drawn here from c2b_pri50_corrected.csv, the same file the Results section
quotes, so the figure and the text come from one source. Compounds whose PRI
is withheld by the domain gate, or for which no verified structure could be
obtained, carry no score and are excluded and counted rather than plotted as
zero.

Prints the per-class medians and the Kruskal-Wallis result, which is what the
caption has to state.
"""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import kruskal  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE / "c2b_pri50_corrected.csv"
FIG = HERE.parent.parent / "figures" / "figS4_pri_by_class.pdf"

# PRI category boundaries, as the index defines them.
BANDS = [(0.70, "High", "#2e7d32"), (0.45, "Moderate", "#f9a825"),
         (0.25, "Low", "#ef6c00")]

CLASSES = [
    ("CLASS_A_ESTABLISHED", "A  Established drugs"),
    ("CLASS_B_NATURAL", "B  Natural products"),
    ("CLASS_C_PROTAC_MACRO", "C  PROTAC / macrocyclic"),
    ("CLASS_D_FRAGMENTS", "D  ZINC fragments"),
]


def main():
    if not SRC.exists():
        raise SystemExit(f"{SRC.name} not found; run c5c_rescore.py first")

    backup = HERE / "figS4_pri_by_class_ORIGINAL.pdf"
    if FIG.exists() and not backup.exists():
        shutil.copy(FIG, backup)

    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    data, dropped = [], {}
    for key, _label in CLASSES:
        vals, out = [], 0
        for r in rows:
            if r.get("group") != key:
                continue
            raw = (r.get("pri_score") or "").strip()
            if not raw:
                out += 1          # withheld by the gate, or no verified structure
                continue
            vals.append(float(raw))
        data.append(np.array(vals))
        dropped[key] = out

    print(f"{'class':26}{'n':>4}{'median':>9}{'mean':>8}{'min':>8}{'max':>8}  excluded")
    for (key, label), vals in zip(CLASSES, data):
        print(f"{label:26}{len(vals):4d}{np.median(vals):9.3f}{vals.mean():8.3f}"
              f"{vals.min():8.3f}{vals.max():8.3f}  {dropped[key]}")

    present = [v for v in data if len(v) >= 2]
    if len(present) >= 2:
        h, p = kruskal(*present)
        print(f"\nKruskal-Wallis across {len(present)} groups: H = {h:.1f}, "
              f"p = {p:.3g}")
    else:
        h = p = float("nan")

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(7.4, 4.4))

    for edge, name, colour in BANDS:
        ax.axhline(edge, ls="--", lw=0.8, color=colour, zorder=0)
        # Right side, inside the axes but clear of the boxes: x=0.2 (near
        # the left spine) collided with the rotated y-axis title.
        ax.text(len(CLASSES) + 0.52, edge + 0.008, name, color=colour,
                fontsize=6.8, va="bottom", ha="right")

    bp = ax.boxplot(data, widths=0.55, patch_artist=True, medianprops=dict(color="k", lw=1.2))
    for patch in bp["boxes"]:
        patch.set_facecolor("#cfd8dc")
        patch.set_edgecolor("#37474f")
    # Every compound shown, so the reader sees the spread behind each box.
    rng = np.random.default_rng(42)
    for i, vals in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.13, 0.13, len(vals)), vals, s=11,
                   color="#1565c0", alpha=0.75, zorder=3, linewidths=0)

    ax.set_xticks(range(1, len(CLASSES) + 1))
    ax.set_xticklabels([f"{lab}\n($n$ = {len(v)})"
                        for (_k, lab), v in zip(CLASSES, data)], fontsize=7.6)
    ax.set_ylabel("Prediction Reliability Index")
    ax.set_ylim(0, 1)
    ax.set_xlim(0.3, len(CLASSES) + 0.7)  # room for the right-anchored band labels
    ax.set_title(f"PRI by structural class, verified structures "
                 f"(Kruskal-Wallis H = {h:.1f}, p = {p:.3g})",
                 loc="left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(FIG)
    print("\nwrote", FIG)


if __name__ == "__main__":
    main()
