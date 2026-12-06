"""Prove the conformal prediction set was reconstructed correctly.

r2_conformal_coverage.py infers which class a singleton set contains, because
the stored CSV records only the set SIZE. That inference follows from the rule
in the Methods (set = {y : P_hat(y) >= 1 - q_hat}), but an inference is not a
measurement, and the coverage result is too consequential to rest on one.

This script recovers q_hat per task from the data itself and checks it is
consistent. For a binary task write m = min(p, 1-p) and M = max(p, 1-p), and
let t = 1 - q_hat. The stated rule forces:

    size 2  <=>  m >= t
    size 1  <=>  m <  t <= M
    size 0  <=>  M <  t

so t must lie in the open-closed window

    ( max(m over size-2 rows) ,  min over size-1 rows of M ]  intersected with
    ( max(M over size-1 rows is irrelevant) ... )

Concretely t must satisfy:
    t >  max(m : size 2)        ... else those rows would not be size 2
    t <= min(M : size 1)        ... else some size-1 row would be size 0
    t >  max(m : size 1)        ... else some size-1 row would be size 2
    t >  max(M : size 0)        ... else some size-0 row would be non-empty
    t <= min(M : size 2) is implied by m >= t for those rows.

If the intersection is non-empty for every task, a single threshold explains
every stored set size, which is only possible if the rule assumed is the rule
used. The inferred q_hat = 1 - t is then reported and can be compared against
the deposited calibrators.
"""
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PRED = HERE.parent / "C2_pri_rank" / "c2_predictions.csv"
OUT = HERE / "r2_conformal_verify_reconstruction.json"


def main():
    df = pd.read_csv(PRED).dropna(subset=["prob", "conformal_set_size"]).copy()
    df["conformal_set_size"] = df["conformal_set_size"].astype(int)
    df["m"] = np.minimum(df["prob"], 1 - df["prob"])
    df["M"] = np.maximum(df["prob"], 1 - df["prob"])

    rows, all_ok = [], True
    for task, g in df.groupby("task", sort=True):
        s0, s1, s2 = (g[g["conformal_set_size"] == k] for k in (0, 1, 2))

        lower = max(
            [s2["m"].max() if len(s2) else -np.inf,
             s1["m"].max() if len(s1) else -np.inf,
             s0["M"].max() if len(s0) else -np.inf]
        )
        upper = min([s1["M"].min() if len(s1) else np.inf,
                     np.inf])

        ok = bool(lower < upper)
        all_ok &= ok
        t = (lower + upper) / 2 if np.isfinite(upper) else lower
        rows.append({
            "task": task,
            "n": int(len(g)),
            "n_size0": int(len(s0)), "n_size1": int(len(s1)), "n_size2": int(len(s2)),
            "t_lower_exclusive": None if not np.isfinite(lower) else round(float(lower), 6),
            "t_upper_inclusive": None if not np.isfinite(upper) else round(float(upper), 6),
            "consistent": ok,
            "implied_q_hat": None if not np.isfinite(t) else round(float(1 - t), 6),
        })

    out = {
        "question": "does one threshold t = 1 - q_hat explain every stored set size?",
        "all_tasks_consistent": bool(all_ok),
        "n_tasks": len(rows),
        "n_consistent": sum(r["consistent"] for r in rows),
        "per_task": rows,
    }
    io.open(OUT, "w", encoding="utf-8").write(json.dumps(out, indent=2))

    print("all tasks consistent: %s  (%d of %d)"
          % (out["all_tasks_consistent"], out["n_consistent"], out["n_tasks"]))
    for r in rows:
        print("  %-13s sizes 0/1/2 = %4d/%4d/%4d   t in (%s, %s]   q_hat ~ %s  %s"
              % (r["task"], r["n_size0"], r["n_size1"], r["n_size2"],
                 r["t_lower_exclusive"], r["t_upper_inclusive"],
                 r["implied_q_hat"], "OK" if r["consistent"] else "INCONSISTENT"))


if __name__ == "__main__":
    main()
