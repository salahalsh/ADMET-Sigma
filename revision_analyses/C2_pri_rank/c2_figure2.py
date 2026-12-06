"""Rebuild Figure 2: ROC curves on the held-out scaffold test sets.

The previous figure's per-task curves disagreed with Table 2 (and with the
trained models) in 11 of 12 TOX21 tasks. Curves are regenerated here by
scoring the test split with the saved RF+GB ensembles directly, which is the
same procedure that produced the metadata Table 2 quotes; the script asserts
that the recomputed AUCs reproduce that metadata before drawing anything.

Note it does NOT reuse c2_predictions.csv: those came through the production
pipeline, which processed 727 of 783 compounds and applies the domain gate, so
its AUCs run about 0.02 higher and would disagree with Table 2.
"""
import json
import shutil
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

HERE = Path(__file__).resolve().parent
APP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x")
FIG = HERE.parent.parent / "figures" / "fig2_roc_curves.pdf"
DC = Path(r"D:\tmp\jcamd_C")

backup = HERE / "fig2_roc_curves_ORIGINAL.pdf"
if FIG.exists() and not backup.exists():
    shutil.copy(FIG, backup)

import deepchem as dc  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

RDLogger.DisableLog("rdApp.*")
# DeepChem's "ECFP" featurizer defaults to 1024 bits; the models were trained on
# 2048-bit ECFP4, so featurise from the SMILES exactly as the platform does.
_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def featurize(smiles_list):
    import numpy as _np
    rows, keep = [], []
    for i, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        rows.append(_np.array(_GEN.GetFingerprint(m), dtype=_np.uint8))
        keep.append(i)
    return _np.vstack(rows), _np.array(keep)


def test_split(name, data_dir):
    loader = {"tox21": dc.molnet.load_tox21, "clintox": dc.molnet.load_clintox}[name]
    tasks, (tr, va, te), _ = loader(featurizer="ECFP", splitter="scaffold", transformers=[],
                                    data_dir=str(data_dir), save_dir=str(data_dir / "save"),
                                    reload=True)
    return list(tasks), te


def predict(model_dir: Path, tasks, X):
    """Mean of the RF and GB probabilities, as the platform computes it.

    joblib.load deserialises pickles and would execute arbitrary code from an
    untrusted file. These checkpoints are first-party: they are the project's
    own, written by scripts/01_train_models.py and tracked in the repository
    alongside the platform that loads them in production.
    """
    out = {}
    for t in tasks:
        safe = t.replace("-", "-")
        rf = model_dir / "checkpoints" / f"{safe}_rf.joblib"
        gb = model_dir / "checkpoints" / f"{safe}_gb.joblib"
        if not rf.exists() or not gb.exists():
            print(f"  no checkpoint for {t}")
            continue
        p = (joblib.load(rf).predict_proba(X)[:, 1] + joblib.load(gb).predict_proba(X)[:, 1]) / 2
        out[t] = p
    return out


panels = {}
for name, folder in [("tox21", DC / "dc_tox21"), ("clintox", DC / "dc_clintox")]:
    tasks, te = test_split(name, folder)
    X, keep = featurize(te.ids)
    probs = predict(APP / "trained_models" / name, tasks, X)
    meta = json.load(open(APP / "trained_models" / name / "metadata.json", encoding="utf-8"))
    ref = meta["per_task_metrics"]["auc_roc"]
    rows, drift = [], []
    for i, t in enumerate(tasks):
        if t not in probs:
            continue
        y, w = te.y[keep, i], te.w[keep, i]
        mask = w != 0
        if y[mask].min() == y[mask].max():
            continue
        auc = roc_auc_score(y[mask], probs[t][mask])
        fpr, tpr, _ = roc_curve(y[mask], probs[t][mask])
        rows.append((t, fpr, tpr, auc))
        if abs(auc - ref[t]) > 0.002:
            drift.append(f"{t}: recomputed {auc:.3f} vs metadata {ref[t]:.3f}")
    panels[name] = (rows, meta)
    print(f"{name}: {len(rows)} tasks, mean AUC {np.mean([r[3] for r in rows]):.3f} "
          f"(metadata {meta['auc_roc']:.3f})")
    if drift:
        print("  DOES NOT REPRODUCE Table 2 - not drawing:")
        for d_ in drift:
            print("   ", d_)
        raise SystemExit(1)

plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3))
for ax, (name, title) in zip(axes, [("tox21", "A  TOX21, 12 tasks"),
                                    ("clintox", "B  ClinTox, 2 tasks")]):
    rows, meta = panels[name]
    cmap = plt.get_cmap("viridis" if name == "tox21" else "tab10")
    for j, (t, fpr, tpr, auc) in enumerate(sorted(rows, key=lambda r: -r[3])):
        ax.plot(fpr, tpr, lw=1.2,
                color=cmap(j / max(1, len(rows) - 1)) if name == "tox21" else cmap(j),
                label=f"{t} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="k")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"{title}; mean AUC = {meta['auc_roc']:.3f}", loc="left", fontsize=9)
    ax.legend(fontsize=5.8 if name == "tox21" else 7, loc="lower right", frameon=False)

fig.tight_layout()
fig.savefig(FIG)
print("wrote", FIG)
