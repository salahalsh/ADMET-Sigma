"""Per-task metrics at the default 0.5 cut-off and at the optimised threshold.

The manuscript makes several claims that need the 0.5 values task by task,
which metadata.json only records as a 12-task mean:

  "raised mean balanced accuracy ... from 0.547 to 0.704, and for
   NR-PPAR-gamma raised sensitivity from 0.000 to 0.812"
  "CT_TOX ... degenerate all-negative classifier at the default threshold
   (balanced accuracy 0.500) and becomes discriminative at the optimised
   threshold of 0.066 (balanced accuracy 0.855)"

Run after install_models.py, so it reads the models the paper will describe.
Writes threshold_metrics.json for update_model_numbers.py to quote.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib  # first-party: this project's own deposited checkpoints
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.metrics import balanced_accuracy_score

RDLogger.DisableLog("rdApp.*")
HERE = Path(__file__).resolve().parent
MODELS = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app"
              r"\admet_x\trained_models")
DC = Path(r"D:\tmp\jcamd_C")


def featurize(ids):
    X, keep = [], []
    for i, smi in enumerate(ids):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        X.append(np.array(AllChem.GetMorganFingerprintAsBitVect(
            m, radius=2, nBits=2048), dtype=np.int64))
        keep.append(i)
    return np.vstack(X), np.array(keep)


def rates(y, call):
    tp = int(((call == 1) & (y == 1)).sum()); fn = int(((call == 0) & (y == 1)).sum())
    tn = int(((call == 0) & (y == 0)).sum()); fp = int(((call == 1) & (y == 0)).sum())
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else 0.0,
        "specificity": tn / (tn + fp) if tn + fp else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y, call)),
        "all_one_class": bool(len(set(call.tolist())) == 1),
    }


def main():
    import deepchem as dc
    out = {}
    for name in ("tox21", "clintox"):
        d = MODELS / name
        meta = json.load(open(d / "metadata.json", encoding="utf-8"))
        loader = {"tox21": dc.molnet.load_tox21, "clintox": dc.molnet.load_clintox}[name]
        dd = DC / f"dc_{name}"
        all_tasks, (_, _, te), _ = loader(featurizer="ECFP", splitter="scaffold",
                                          transformers=[], data_dir=str(dd),
                                          save_dir=str(dd / "save"), reload=True)
        all_tasks = list(all_tasks)
        X, keep = featurize(te.ids)

        per = {}
        for t in meta["tasks"]:
            i = all_tasks.index(t)
            m = te.w[keep, i] != 0
            y = te.y[keep, i][m]
            rf = joblib.load(d / "checkpoints" / f"{t}_rf.joblib")
            gb = joblib.load(d / "checkpoints" / f"{t}_gb.joblib")
            p = (rf.predict_proba(X[m])[:, 1] + gb.predict_proba(X[m])[:, 1]) / 2
            thr = meta["optimal_thresholds"][t]
            per[t] = {"threshold": thr,
                      "at_half": rates(y, (p >= 0.5).astype(int)),
                      "at_threshold": rates(y, (p >= thr).astype(int)),
                      "n_test": int(m.sum()), "n_positive": int(y.sum()),
                      "positive_rate": float(y.mean())}
            h, o = per[t]["at_half"], per[t]["at_threshold"]
            print(f"  {t:16} thr {thr:.3f}  bal.acc {h['balanced_accuracy']:.3f}"
                  f" -> {o['balanced_accuracy']:.3f}   sens "
                  f"{h['sensitivity']:.3f} -> {o['sensitivity']:.3f}"
                  + ("   (degenerate at 0.5)" if h["all_one_class"] else ""))

        aucs = meta["per_task_metrics"]["auc_roc"]
        best = max(aucs, key=aucs.get)
        worst = min(aucs, key=aucs.get)
        out[name] = {
            "per_task": per,
            "mean_balanced_accuracy_at_half": float(np.mean(
                [v["at_half"]["balanced_accuracy"] for v in per.values()])),
            "mean_balanced_accuracy_at_threshold": float(np.mean(
                [v["at_threshold"]["balanced_accuracy"] for v in per.values()])),
            "best_task": {"task": best, "auc": aucs[best]},
            "worst_task": {"task": worst, "auc": aucs[worst]},
        }
        print(f"== {name}: mean balanced accuracy "
              f"{out[name]['mean_balanced_accuracy_at_half']:.3f} -> "
              f"{out[name]['mean_balanced_accuracy_at_threshold']:.3f}; "
              f"best {best} {aucs[best]:.3f}, worst {worst} {aucs[worst]:.3f}")

    json.dump(out, open(HERE / "threshold_metrics.json", "w"), indent=2)
    print("\nwrote", HERE / "threshold_metrics.json")


if __name__ == "__main__":
    main()
