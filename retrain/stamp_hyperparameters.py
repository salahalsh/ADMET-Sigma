"""Make config.json describe the artefact instead of describing the intent.

The deposited models were fitted with GradientBoosting subsample=1.0 while
Methods states 0.8, and nothing in the deposit revealed it: config.json held a
hand-maintained summary (rf_trees, gb_lr, gb_max_depth ...) with no subsample
key at all. That is almost certainly how the metrics (0.710, computed from a
subsample=0.8 run) and the saved checkpoints (subsample=1.0, which re-score to
0.727) came from two different runs without anyone noticing.

So config.json is rewritten here from the fitted estimators' own get_params(),
plus the library versions that produced them. A parameter cannot now drift from
the record without the record changing too.

The summary keys the platform already reads are preserved, and are asserted
against the real parameters rather than trusted.

  python stamp_hyperparameters.py            # report
  python stamp_hyperparameters.py --apply
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn

HERE = Path(__file__).resolve().parent
STAGE = HERE / "staging"

# config.json keys the platform and the paper already quote, and the fitted
# parameter each one claims to summarise.
CLAIMS = {
    "rf_trees": ("rf", "n_estimators"),
    "rf_max_depth": ("rf", "max_depth"),
    "gb_trees": ("gb", "n_estimators"),
    "gb_max_depth": ("gb", "max_depth"),
    "gb_lr": ("gb", "learning_rate"),
    "gb_subsample": ("gb", "subsample"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    bad = []

    for name in ("tox21", "clintox"):
        d = STAGE / name
        if not (d / "metadata.json").exists():
            print(f"{name}: not staged yet, skipping")
            continue
        meta = json.load(open(d / "metadata.json", encoding="utf-8"))
        task = meta["tasks"][0]
        # joblib.load unpickles, which would run arbitrary code from an
        # untrusted file. These are first-party: retrain_models.py wrote them
        # into ./staging minutes ago in this same workflow, and reading the
        # fitted estimator is the only way to learn its real parameters.
        rf = joblib.load(d / "checkpoints" / f"{task}_rf.joblib")
        gb = joblib.load(d / "checkpoints" / f"{task}_gb.joblib")
        got = {"rf": rf.get_params(), "gb": gb.get_params()}

        print(f"\n== {name} (parameters read from {task}) ==")
        summary = {}
        for key, (which, param) in CLAIMS.items():
            v = got[which][param]
            summary[key] = v
            print(f"  {key:16} = {v}")

        # Every per-task estimator must share the architecture; a single task
        # fitted differently would make the summary a lie for the others.
        for t in meta["tasks"][1:]:
            for which, suffix in (("rf", "_rf"), ("gb", "_gb")):
                p = joblib.load(d / "checkpoints" / f"{t}{suffix}.joblib").get_params()
                diff = {k: (p[k], got[which][k]) for k in got[which]
                        if k != "n_jobs" and p.get(k) != got[which][k]}
                if diff:
                    bad.append(f"{name}/{t} {which}: {diff}")

        cfg = {
            "model_type": "sklearn_ensemble",
            "featurizer": "ECFP4",
            "fp_bits": int(meta["n_features"]),
            "fp_radius": 2,
            "splitter": "scaffold",
            **summary,
            # The full fitted parameters, so the record is complete rather
            # than a selection someone has to remember to extend.
            "rf_params": {k: v for k, v in sorted(got["rf"].items())},
            "gb_params": {k: v for k, v in sorted(got["gb"].items())},
            "versions": {
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
                "joblib": joblib.__version__,
                "python": platform.python_version(),
            },
        }
        if a.apply:
            json.dump(cfg, open(d / "config.json", "w"), indent=2, default=str)
            meta["hyperparameters"] = {k: v for k, v in cfg.items()
                                       if k not in ("rf_params", "gb_params")}
            meta["hyperparameters"]["random_state"] = got["rf"]["random_state"]
            # This string becomes the row's ml_model_version and is rendered
            # in the UI as "model v<version>", so it stays a plain semantic
            # version rather than naming a journal revision. The previous
            # deposit was 1.0.0.
            meta["version"] = "2.0.0"
            json.dump(meta, open(d / "metadata.json", "w"), indent=2, default=str)
            print(f"  config.json and metadata rewritten (version "
                  f"{meta['version']})")

    if bad:
        print("\nESTIMATORS DISAGREE ON ARCHITECTURE:")
        for b in bad:
            print("  ", b)
        raise SystemExit(1)
    if not a.apply:
        print("\ndry run; pass --apply to rewrite config.json")


if __name__ == "__main__":
    main()
