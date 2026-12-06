"""Round 2, Reviewer 2 comment 12: is 55.8% four-class BCS accuracy above chance?

The phrase "it is well above chance" was asserted in the Round 1 manuscript
with no test behind it, and the reviewer is right to object. This script
supplies the test and, separately, the honest definition of "chance", which
for four classes with unequal marginals is NOT 25%.

Three baselines are reported, because they answer different questions:

  * uniform    - random choice among the 4 classes (25.0%). The naive reading
                 of "chance", and the least meaningful here.
  * majority   - always predict the most common experimental class. The
                 baseline a classifier has to beat to be worth anything.
  * independent- expected agreement if prediction and truth were independent
                 but each kept its own observed marginal distribution. This is
                 Cohen's kappa's p_e, and it is the right "chance" for this
                 confusion matrix.

The permutation test shuffles the predicted labels, which preserves both
marginal distributions exactly and destroys only the pairing, so it tests
precisely the claim at issue: does the prediction-truth correspondence carry
information beyond the two marginals?

Run:
  PYTHONNOUSERSITE=1 python r2_bcs_permutation.py
"""
import csv
import json
import io
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "C3_bcs" / "c3_bcs_per_drug_corrected.csv"
N_PERM = 100000
SEED = 20261206

# BCS classes are ordered I < II < III < IV only in label space, not on a
# single axis: II and III differ in *which* axis fails, so "adjacent" means
# one axis wrong, which is the pairs {I,II}, {I,III}, {II,IV}, {III,IV}.
ONE_AXIS_APART = {
    frozenset(("I", "II")),
    frozenset(("I", "III")),
    frozenset(("II", "IV")),
    frozenset(("III", "IV")),
}


def adjacent_ok(a, b):
    return a == b or frozenset((a, b)) in ONE_AXIS_APART


def main():
    rows = list(csv.DictReader(io.open(SRC, encoding="utf-8")))
    exp = np.array([r["experimental"].strip() for r in rows])
    pred = np.array([r["predicted"].strip() for r in rows])
    n = len(rows)

    obs_acc = float((exp == pred).mean())
    obs_adj = float(np.mean([adjacent_ok(a, b) for a, b in zip(exp, pred)]))
    obs_kappa = float(cohen_kappa_score(exp, pred))

    exp_counts = Counter(exp)
    pred_counts = Counter(pred)

    # Baseline 1: uniform over the 4 classes.
    uniform = 1.0 / 4

    # Baseline 2: always the most common experimental class.
    majority_class, majority_n = exp_counts.most_common(1)[0]
    majority = majority_n / n

    # Baseline 3: expected agreement under independence, each keeping its own
    # observed marginal. This is kappa's p_e.
    classes = sorted(set(exp) | set(pred))
    independent = sum(
        (exp_counts.get(c, 0) / n) * (pred_counts.get(c, 0) / n) for c in classes
    )

    rng = np.random.default_rng(SEED)
    perm_acc = np.empty(N_PERM)
    perm_adj = np.empty(N_PERM)
    shuffled = pred.copy()
    for i in range(N_PERM):
        rng.shuffle(shuffled)
        perm_acc[i] = (exp == shuffled).mean()
        perm_adj[i] = np.mean([adjacent_ok(a, b) for a, b in zip(exp, shuffled)])

    # Add-one (Davison-Hinkley) p-value: never reports exactly zero, which
    # would overstate what 1e5 permutations can resolve.
    p_acc = (1 + int((perm_acc >= obs_acc).sum())) / (1 + N_PERM)
    p_adj = (1 + int((perm_adj >= obs_adj).sum())) / (1 + N_PERM)

    out = {
        "source": str(SRC.relative_to(HERE.parent.parent)),
        "n": n,
        "n_permutations": N_PERM,
        "seed": SEED,
        "observed": {
            "four_class_accuracy": round(obs_acc, 4),
            "adjacent_or_correct": round(obs_adj, 4),
            "cohens_kappa": round(obs_kappa, 4),
        },
        "baselines": {
            "uniform_4_class": round(uniform, 4),
            "majority_class": {
                "class": majority_class,
                "accuracy": round(majority, 4),
            },
            "independent_marginals_p_e": round(independent, 4),
        },
        "permutation_null_four_class": {
            "mean": round(float(perm_acc.mean()), 4),
            "sd": round(float(perm_acc.std(ddof=1)), 4),
            "p2.5": round(float(np.percentile(perm_acc, 2.5)), 4),
            "p97.5": round(float(np.percentile(perm_acc, 97.5)), 4),
            "max": round(float(perm_acc.max()), 4),
            "p_value": p_acc,
        },
        "permutation_null_adjacent": {
            "mean": round(float(perm_adj.mean()), 4),
            "sd": round(float(perm_adj.std(ddof=1)), 4),
            "p_value": p_adj,
        },
        "class_distribution": {
            "experimental": dict(sorted(exp_counts.items())),
            "predicted": dict(sorted(pred_counts.items())),
        },
    }

    io.open(HERE / "r2_bcs_permutation.json", "w", encoding="utf-8").write(
        json.dumps(out, indent=2) + "\n"
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
