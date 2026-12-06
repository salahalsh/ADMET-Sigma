"""Rebuild Supplementary Figure S3 from real, live-queried consensus data.

The shipped figure and its caption were fabricated: no generator script
exists anywhere in the project (searched exhaustively), the caption's four
"property categories" (Physicochemical, Absorption/Distribution, Metabolism,
Toxicity) do not match consensus_scoring.py's actual domains (physicochemical,
clinical, toxicity -- confirmed by reading PROPERTY_DOMAINS directly), the
cited per-category means cannot be derived from anything the service
computes, and its "<0.60" disagreement threshold contradicts the service's
real default (flag below 0.70, confirmed in consensus_scoring.py and already
stated correctly in the main text, manuscript.tex line 295).

What IS real, per C4_consensus_audit.md's code audit: with Deep-PK down
(which the manuscript's own measurement puts at ~30% of requests), the only
properties two engines independently report under the same key are the four
Tox21 stress-response composites: hepatotoxicity_ml, cardiotoxicity_ml,
nephrotoxicity_ml, neurotoxicity_ml. The audit also notes one caveat worth
repeating in the caption: these are a trained-model composite on one side and
a separate SMARTS-rule score on the other, sharing a name rather than
necessarily measuring the identical construct, so "agreement" here is a
diagnostic, not a validation.

Reads retrain/figS3_real_consensus.json (produced by
retrain/figS3_real_consensus.py, which queried the live ADMETAggregator in
engine='MULTI' mode for all 20 compounds; 20/20 runs used exactly
['rdkit', 'ml_toxicity', 'trained_ml'] -- Deep-PK did not respond once in
that run, which is itself the reproducible case, not a dropout to work
around).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REV = HERE.parent.parent
DATA = REV / "retrain" / "figS3_real_consensus.json"
FIG = REV / "figures" / "figS3_consensus_heatmap.pdf"

PROPS = ["hepatotoxicity_ml", "cardiotoxicity_ml", "nephrotoxicity_ml", "neurotoxicity_ml"]
LABELS = ["Hepatotoxicity\n(Tox21 composite)", "Cardiotoxicity\n(Tox21 composite)",
         "Nephrotoxicity\n(Tox21 composite)", "Neurotoxicity\n(Tox21 composite)"]
DISAGREEMENT_THRESHOLD = 0.70  # matches consensus_scoring.py and manuscript.tex:295


def main():
    if not DATA.exists():
        raise SystemExit(f"{DATA} not found; run retrain/figS3_real_consensus.py first")

    backup = HERE / "figS3_consensus_heatmap_ORIGINAL.pdf"
    if FIG.exists() and not backup.exists():
        shutil.copy(FIG, backup)

    d = json.load(open(DATA, encoding="utf-8"))
    names = list(d)
    missing = [n for n in names if any(p not in (d[n].get("per_property_agreement") or {})
                                       for p in PROPS)]
    if missing:
        raise SystemExit(f"these compounds are missing one of {PROPS}: {missing} "
                         f"-- Deep-PK responding would not add these properties, so "
                         f"this means the MULTI engine itself returned incompletely "
                         f"and the run should be investigated, not silently dropped.")

    mat = np.array([[d[n]["per_property_agreement"][p] for p in PROPS] for n in names])
    flagged = mat < DISAGREEMENT_THRESHOLD

    print(f"{'compound':16}" + "".join(f"{l.splitlines()[0]:>16}" for l in LABELS))
    for n, row, fl in zip(names, mat, flagged):
        print(f"{n:16}" + "".join(
            f"{v:14.3f}{'*' if f else ' ':>2}" for v, f in zip(row, fl)))
    print(f"\ncolumn means: " +
         ", ".join(f"{p}={mat[:, i].mean():.3f}" for i, p in enumerate(PROPS)))
    print(f"disagreement threshold: < {DISAGREEMENT_THRESHOLD}  "
         f"({flagged.sum()} of {flagged.size} cells flagged)")

    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(6.4, 9.0))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")

    ax.set_xticks(range(len(PROPS)))
    ax.set_xticklabels(LABELS, fontsize=7.3)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7.8)
    ax.set_title("Inter-engine agreement, trained-model composite vs.\n"
                 "SMARTS-rule score sharing the same key", fontsize=9.5,
                 loc="left", pad=10)

    for i in range(len(names)):
        for j in range(len(PROPS)):
            v = mat[i, j]
            colour = "white" if v < 0.35 or v > 0.85 else "black"
            # Number stays centred; the flag is a small marker in the
            # top-right corner of the cell, not sharing the number's
            # position -- an earlier version of this script (and the
            # original, fabricated figure it replaces) placed both at the
            # same point and the digits and the X merged illegibly.
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.2,
                    fontweight="bold" if flagged[i, j] else "normal", color=colour)
            if flagged[i, j]:
                ax.text(j + 0.37, i - 0.32, "X", ha="right", va="top",
                        fontsize=8, fontweight="bold", color=colour)

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Agreement score", fontsize=8)

    fig.text(0.02, -0.01,
             f"X = disagreement flag (agreement < {DISAGREEMENT_THRESHOLD}, "
             f"the service's own default)", fontsize=7, ha="left")
    fig.tight_layout()
    fig.savefig(FIG, bbox_inches="tight")
    print("\nwrote", FIG)


if __name__ == "__main__":
    main()
