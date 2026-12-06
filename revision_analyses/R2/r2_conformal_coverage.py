"""Empirical coverage of the conformal prediction sets on held-out TOX21 data.

Why this exists
---------------
The Methods fix alpha = 0.10 and describe a single-class set as the model
"committing to a call at the 90% level", but no empirical coverage is reported
anywhere in the paper. Validity is the one property a conformal predictor
formally offers, so stating the nominal level and never measuring the realised
one is the same defect the reviewer identified for feature importances: an
advertised capability that is never demonstrated.

How the set is reconstructed
----------------------------
Exactly from the rule stated in the Methods, not from a re-implementation.
The nonconformity score is s = 1 - P_hat(class) and the set is the classes
whose score does not exceed q_hat, i.e. {y : P_hat(y) >= 1 - q_hat}. For a
binary task P_hat(1) = p and P_hat(0) = 1 - p, so:

  * size 2  both classes qualify, the set covers the label whatever it is;
  * size 1  only the class with the larger probability qualifies, so the set
            covers iff the label equals (p >= 0.5);
  * size 0  neither qualifies, the set covers nothing.

Only `conformal_set_size`, `prob` and `label` are therefore needed, and the
Youden decision threshold is deliberately NOT used: the conformal set is
defined by q_hat, not by the operating point chosen for reporting a call.

Reported
--------
Marginal coverage over all scored predictions, per task coverage, the
singleton rate, and coverage conditional on set size. Also a Wilson interval
on the marginal coverage, so the comparison with 0.90 is not eyeballed.
"""
import io
import json
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PRED = HERE.parent / "C2_pri_rank" / "c2_predictions.csv"
OUT = HERE / "r2_conformal_coverage.json"

ALPHA = 0.10
NOMINAL = 1 - ALPHA


def wilson(k, n, z=1.959963984540054):
    """Wilson score interval; exact-ish and well behaved near 0 and 1."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (centre - half, centre + half)


def main():
    df = pd.read_csv(PRED)
    need = {"task", "label", "prob", "conformal_set_size"}
    missing = need - set(df.columns)
    assert not missing, "missing columns: %s" % sorted(missing)

    df = df.dropna(subset=["label", "prob", "conformal_set_size"]).copy()
    df["conformal_set_size"] = df["conformal_set_size"].astype(int)
    df["label"] = df["label"].astype(int)

    sizes = sorted(df["conformal_set_size"].unique().tolist())
    assert set(sizes) <= {0, 1, 2}, "unexpected set sizes: %s" % sizes

    # The singleton holds the higher-probability class, by the rule above.
    singleton_class = (df["prob"] >= 0.5).astype(int)
    covered = (
        (df["conformal_set_size"] == 2)
        | ((df["conformal_set_size"] == 1) & (df["label"] == singleton_class))
    )
    df["covered"] = covered

    n = int(len(df))
    k = int(covered.sum())
    lo, hi = wilson(k, n)

    by_task = []
    for task, g in df.groupby("task", sort=True):
        gn, gk = int(len(g)), int(g["covered"].sum())
        glo, ghi = wilson(gk, gn)
        by_task.append({
            "task": task,
            "n": gn,
            "coverage": round(gk / gn, 4),
            "coverage_95ci": [round(glo, 4), round(ghi, 4)],
            "singleton_rate": round(float((g["conformal_set_size"] == 1).mean()), 4),
            "empty_rate": round(float((g["conformal_set_size"] == 0).mean()), 4),
            "both_rate": round(float((g["conformal_set_size"] == 2).mean()), 4),
            "covers_nominal": bool(ghi >= NOMINAL and glo <= NOMINAL),
        })

    by_size = {}
    for s in sizes:
        g = df[df["conformal_set_size"] == s]
        by_size[str(s)] = {
            "n": int(len(g)),
            "share": round(float(len(g) / n), 4),
            "coverage": round(float(g["covered"].mean()), 4),
        }

    # Class-conditional coverage. Split conformal guarantees the MARGINAL
    # rate only, and on tasks with roughly 11% actives a predictor that
    # mostly emits the singleton {inactive} can hit 0.90 marginally while
    # covering actives far less often. Reporting marginal coverage alone
    # would repeat, in a new place, the error of reporting a composite and
    # not the component that carries the weakness.
    by_class = {}
    for lab in (0, 1):
        g = df[df["label"] == lab]
        gn, gk = int(len(g)), int(g["covered"].sum())
        clo, chi = wilson(gk, gn)
        by_class[str(lab)] = {
            "n": gn,
            "share": round(gn / n, 4),
            "coverage": round(gk / gn, 4),
            "coverage_95ci": [round(clo, 4), round(chi, 4)],
            "covers_nominal": bool(chi >= NOMINAL and clo <= NOMINAL),
            "meets_nominal": bool(chi >= NOMINAL),
        }

    # Accuracy of the singleton calls, which is what a user actually acts on.
    sing = df[df["conformal_set_size"] == 1]
    out = {
        "source": str(PRED.relative_to(HERE.parent.parent)),
        "alpha": ALPHA,
        "nominal_coverage": NOMINAL,
        "n_predictions": n,
        "marginal_coverage": round(k / n, 4),
        "marginal_coverage_95ci": [round(lo, 4), round(hi, 4)],
        "nominal_inside_ci": bool(lo <= NOMINAL <= hi),
        "shortfall_vs_nominal": round(NOMINAL - k / n, 4),
        "set_size_distribution": by_size,
        "class_conditional_coverage": by_class,
        "singleton_rate": round(float((df["conformal_set_size"] == 1).mean()), 4),
        "singleton_accuracy": round(float(sing["covered"].mean()), 4) if len(sing) else None,
        "n_tasks": len(by_task),
        "n_tasks_whose_ci_includes_nominal": sum(t["covers_nominal"] for t in by_task),
        "per_task": by_task,
    }

    io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, indent=2))

    print("n = %d predictions over %d tasks" % (n, len(by_task)))
    print("marginal coverage  %.4f  (95%% CI %.4f-%.4f), nominal %.2f"
          % (out["marginal_coverage"], lo, hi, NOMINAL))
    print("nominal inside CI: %s   shortfall %.4f"
          % (out["nominal_inside_ci"], out["shortfall_vs_nominal"]))
    print("set sizes:", {s: by_size[s]["share"] for s in by_size})
    for lab in ("0", "1"):
        c = by_class[lab]
        print("class %s (n=%d, %.1f%% of rows): coverage %.4f [%.4f, %.4f]"
              % (lab, c["n"], c["share"] * 100, c["coverage"],
                 c["coverage_95ci"][0], c["coverage_95ci"][1]))
    print("tasks whose CI includes 0.90: %d of %d"
          % (out["n_tasks_whose_ci_includes_nominal"], len(by_task)))
    for t in by_task:
        print("  %-12s n=%4d cov=%.3f [%.3f, %.3f] singleton=%.3f"
              % (t["task"], t["n"], t["coverage"], t["coverage_95ci"][0],
                 t["coverage_95ci"][1], t["singleton_rate"]))


if __name__ == "__main__":
    main()
