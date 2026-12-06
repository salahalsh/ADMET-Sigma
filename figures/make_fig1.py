#!/usr/bin/env python3
"""Regenerate Figure 1 (architecture) for the JCAMD revision.

Self-contained on purpose. The original lives in
``../Revised/scripts/regenerate_figures.py``, whose figure keys no longer
match this folder (its ``fig2`` is the PRI panel, ours is the ROC curves) and
whose own docstring warns that its data figures are synthetic placeholders.
Running that script here would overwrite figures 2 to 8, which were
regenerated from real outputs by the scripts in ``../retrain``. Panels A and C
are reproduced from it unchanged; only panel B differs, and only in content.

Panel B fix (second revision, 2026-12-06)
-----------------------------------------
Panel B was titled "Translational Modules" and drew ten cards, but the ten
were not the ten modules:

  * "ML models (TOX21 / ClinTox)" and "Consensus scoring" are not
    translational modules at all. They are Tier 3 and the consensus step, and
    both are already drawn in panel A, so the figure showed them twice and
    implied they belonged to a layer they do not.
  * "Conformal prediction" IS in the pipeline but is not a translational
    module either: with the applicability-domain assessment it supplies an
    uncertainty signal that the PRI consumes.
  * The applicability-domain assessment and comparative drug profiling, both
    of which have their own Methods subsection, were missing entirely.

So the caption said ten translational modules, the Methods described eight,
and the figure drew ten boxes that were neither set. Panel B now draws the
ten enhanced feature modules the code actually runs, grouped so that the two
uncertainty signals are visibly distinguished from the eight translational
modules, and the panel is retitled accordingly. The eight are exactly those
listed in the Introduction: PRI, CDS, BCS classification, Phase I metabolite
prediction, CYP DDI flagging, comparative drug profiling, bRo5/PROTAC
assessment and AOP annotation.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

FONTSIZE = {"annotation": 11, "title": 13, "small": 9, "tiny": 8}
DPI = 300
OUTPUT_DIR = Path(__file__).resolve().parent


def _apply_global_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": FONTSIZE["annotation"],
        "axes.titlesize": FONTSIZE["title"],
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
        "patch.linewidth": 0.6,
    })


def _add_rounded_box(ax, xy, width, height, text, facecolor="#DCEEFB",
                     edgecolor="#2C6FAC", fontsize=None, text_color="black",
                     pad=0.3, boxstyle=None, linespacing=1.6, ha="center"):
    """Rounded rectangle with centred multi-line text.

    `pad` is in data units and is added to every side before rounding, so
    boxes stepped `step` apart need `step - 2*pad` of clear nominal gap or
    their outlines collide. Callers must pass their own line breaks: `wrap`
    measures against the axes, not against this patch, so it does not keep a
    long line inside the box.
    """
    if fontsize is None:
        fontsize = FONTSIZE["annotation"]
    if boxstyle is None:
        boxstyle = "round,pad=%s" % pad
    box = FancyBboxPatch(xy, width, height, boxstyle=boxstyle,
                         facecolor=facecolor, edgecolor=edgecolor,
                         linewidth=1.2)
    ax.add_patch(box)
    ax.text(xy[0] + width / 2, xy[1] + height / 2, text, ha=ha, va="center",
            fontsize=fontsize, color=text_color, weight="bold",
            linespacing=linespacing)
    return box


def _draw_arrow(ax, start, end, color="#2C6FAC"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.5,
                                shrinkA=2, shrinkB=2))


def fig1_architecture():
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.45, 1.15], hspace=0.12,
                          wspace=0.28)

    # --- Panel C: end-to-end data flow, full width across the top --------
    ax_c = fig.add_subplot(gs[0, :])
    ax_c.set_xlim(0, 20)
    ax_c.set_ylim(0.8, 4.2)
    ax_c.axis("off")
    ax_c.set_title("C  End-to-End Data Flow", fontsize=FONTSIZE["title"],
                   fontweight="bold", loc="left", pad=10)

    flow_boxes = [
        (0.4, 1.3, 3.2, 2.4, "SMILES\nInput", "#EAF2F8", "#2C6FAC"),
        (4.3, 1.3, 3.2, 2.4, "Molecular\nParsing", "#EFEAF6", "#8E44AD"),
        (8.2, 1.3, 3.2, 2.4, "Three-Tier +\nConsensus Engine", "#FDF2E3", "#B9770E"),
        # Was "Translational Modules". The stage runs all ten enhanced
        # feature modules, only eight of which are translational.
        (12.1, 1.3, 3.2, 2.4, "Feature\nModules", "#E8F6F3", "#16A085"),
        (16.0, 1.3, 3.6, 2.4, "Structured\nADMET Report", "#FCECEB", "#C0392B"),
    ]
    for (x, y, w, h, txt, fc, ec) in flow_boxes:
        _add_rounded_box(ax_c, (x, y), w, h, txt, facecolor=fc, edgecolor=ec,
                         fontsize=FONTSIZE["annotation"], pad=0.18)
    for i in range(len(flow_boxes) - 1):
        x1 = flow_boxes[i][0] + flow_boxes[i][2]
        x2 = flow_boxes[i + 1][0]
        mid_y = flow_boxes[i][1] + flow_boxes[i][3] / 2
        _draw_arrow(ax_c, (x1 + 0.1, mid_y), (x2 - 0.1, mid_y))

    # --- Panel A: three-tier engine plus consensus -----------------------
    ax_a = fig.add_subplot(gs[1, 0])
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 11)
    ax_a.axis("off")
    ax_a.set_title("A  Three-Tier Prediction Engine",
                   fontsize=FONTSIZE["title"], fontweight="bold", loc="left",
                   pad=10)

    tiers = [
        (1.3, 8.4, 7.4, 1.5,
         "Tier 1: RDKit physicochemical\nproperties and structural alerts",
         "#D5F5E3", "#27AE60"),
        (1.3, 6.1, 7.4, 1.5,
         "Tier 2: Deep-PK API\n(Neural network ADMET predictions)",
         "#D6EAF8", "#2C6FAC"),
        (1.3, 3.8, 7.4, 1.5,
         "Tier 3: Trained ML Models\n(RF + GB on TOX21 / ClinTox)",
         "#F9EBEA", "#E74C3C"),
    ]
    for (x, y, w, h, txt, fc, ec) in tiers:
        _add_rounded_box(ax_a, (x, y), w, h, txt, facecolor=fc, edgecolor=ec,
                         fontsize=FONTSIZE["annotation"], pad=0.15)
    for y_start, y_end in [(8.4, 7.6), (6.1, 5.3)]:
        _draw_arrow(ax_a, (5, y_start), (5, y_end + 0.05))

    # Consensus aggregates all three tiers, so it is set apart by a dashed
    # divider and three converging arrows rather than chained on as a fourth.
    ax_a.plot([0.8, 9.2], [3.35, 3.35], ls=(0, (4, 3)), lw=1.0,
              color="#999999")
    _add_rounded_box(
        ax_a, (1.3, 0.1), 7.4, 2.0,
        "Source Priority and Consensus\n(fixed engine priority per endpoint,\n"
        "inter-engine agreement reported)",
        facecolor="#FEF9E7", edgecolor="#F39C12",
        fontsize=FONTSIZE["annotation"], pad=0.15,
        boxstyle="round,pad=0.15,rounding_size=0.25")
    for tier_x in (2.6, 5.0, 7.4):
        _draw_arrow(ax_a, (tier_x, 3.75), (tier_x, 2.2), color="#B9770E")

    # --- Panel B: the ten enhanced feature modules -----------------------
    ax_b = fig.add_subplot(gs[1, 1])
    ax_b.set_xlim(0, 10)
    ax_b.set_ylim(0, 11)
    ax_b.axis("off")
    ax_b.set_title("B  Enhanced Feature Modules",
                   fontsize=FONTSIZE["title"], fontweight="bold", loc="left",
                   pad=10)

    # Ten cards, matching the ten stages the feature pipeline runs. The two
    # uncertainty signals are in their own row and labelled as feeding the
    # PRI, so the eight translational modules of the Methods are readable off
    # the figure rather than having to be counted against it.
    groups = [
        ("Uncertainty signals (consumed by the PRI)", "#16A085",
         ["Applicability-domain\nassessment", "Conformal\nprediction"]),
        ("Reliability", "#16A085",
         ["PRI\n(Prediction Reliability Index)"]),
        ("Clinical translation", "#8E44AD",
         ["CDS\n(Clinical Developability Score)",
          "BCS classification\nand formulation"]),
        ("Safety and mechanism", "#C0392B",
         ["DDI\n(CYP inhibition flagging)",
          "AOP annotation\n(17 curated pathways)"]),
        ("Expanded chemical space and profiling", "#B9770E",
         ["Phase I metabolite\nprediction", "bRo5 / PROTAC\nassessment",
          "Comparative drug\nprofiling"]),
    ]
    assert sum(len(items) for _, _, items in groups) == 10, \
        "panel B must draw the ten enhanced feature modules"

    # Geometry note: _add_rounded_box pads by `pad` on EVERY side, so the
    # clear space between two cards is gap - 2*pad and the clear space
    # between a card and the group label below it is row_h - card_h - 2*pad
    # - label_offset. At the original 2.00/1.35/0.25 both of those came out
    # near zero and the cards touched each other and their neighbouring
    # labels. These values leave about 0.2 and 0.5 data units respectively.
    row_h = 2.05
    card_h = 1.15
    pad = 0.12
    margin = 0.15
    gap = 0.45
    label_off = 0.25
    span = 10 - 2 * margin
    for gi, (label, col, items) in enumerate(groups):
        y0 = 10.3 - gi * row_h
        ax_b.text(margin, y0 + label_off, label, fontsize=FONTSIZE["small"],
                  fontweight="bold", color=col, va="bottom")
        n = len(items)
        w = (span - gap * (n - 1)) / n
        # A single card keeps the two-column width so it does not stretch
        # across the panel and read as a wider category than its neighbours.
        if n == 1:
            w = min(w, (span - gap) / 2)
        fs = FONTSIZE["tiny"] if n == 3 else FONTSIZE["small"]
        for ci, item in enumerate(items):
            x = margin + ci * (w + gap)
            _add_rounded_box(ax_b, (x, y0 - card_h), w, card_h, item,
                             facecolor=col + "22", edgecolor=col,
                             fontsize=fs, pad=pad, linespacing=1.4)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(str(OUTPUT_DIR / ("fig1_architecture.%s" % ext)),
                    dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print("wrote fig1_architecture.pdf / .png to %s" % OUTPUT_DIR)


if __name__ == "__main__":
    _apply_global_style()
    fig1_architecture()
