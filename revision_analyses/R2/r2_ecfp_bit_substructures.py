"""Round 2, Reviewer 2 comment 2: demonstrate the per-feature importances.

The Round 1 manuscript justified the RF+GB architecture partly on
"interpretable per-feature importances that support mechanistic
understanding", and then never showed one. The reviewer is right that this is
an unsupported advantage.

This script supplies the missing demonstration for a single endpoint. It is
deliberately scoped as an illustration, not as mechanistic validation, for two
reasons that the manuscript must state plainly:

  1. Gini importance is direction-agnostic. A bit can be important because it
     marks actives or because it marks inactives. Importance alone says
     nothing mechanistic, so every bit here is reported together with its
     enrichment in actives, which is what supplies the direction.
  2. A single ECFP4 bit is a hashed atom environment, not a pharmacophore.
     Several distinct substructures can collide into one bit, so we report how
     many distinct environments map to each bit rather than implying a
     one-to-one reading.

NR-AhR is chosen because it is the best-performing TOX21 task in the deposit
(AUC-ROC 0.815) and because aryl hydrocarbon receptor activation by planar
polycyclic aromatics is uncontested, so a reader can judge whether the
recovered substructures are chemically sensible rather than taking our word.

Run:
  PYTHONNOUSERSITE=1 python r2_ecfp_bit_substructures.py
"""
import io
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
MODELS = Path(
    r"d:\myTools\Tool - InsilicoX Project\insilicox_web_app\admet_x\trained_models\tox21"
)
DC_DIR = Path(r"D:\tmp\jcamd_C") / "dc_tox21"

TASK = "NR-AhR"
RADIUS = 2
N_BITS = 2048
TOP_N = 12


def fingerprint_with_bitinfo(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None, None, None
    bi = {}
    fp = AllChem.GetMorganFingerprintAsBitVect(
        m, radius=RADIUS, nBits=N_BITS, bitInfo=bi
    )
    return np.array(fp, dtype=np.uint8), m, bi


def env_smiles(mol, atom_idx, radius):
    """The substructure that set a bit, as SMILES."""
    if radius == 0:
        a = mol.GetAtomWithIdx(atom_idx)
        return f"[{a.GetSymbol()}]" + ("(arom)" if a.GetIsAromatic() else "")
    env = Chem.FindAtomEnvironmentOfRadiusN(mol, radius, atom_idx)
    if not env:
        return None
    amap = {}
    sub = Chem.PathToSubmol(mol, env, atomMap=amap)
    try:
        return Chem.MolToSmiles(sub)
    except Exception:
        return None


def main():
    import deepchem as dc

    tasks, (tr, _, _), _ = dc.molnet.load_tox21(
        featurizer="ECFP",
        splitter="scaffold",
        transformers=[],
        data_dir=str(DC_DIR),
        save_dir=str(DC_DIR / "save"),
        reload=True,
    )
    tasks = list(tasks)
    ti = tasks.index(TASK)

    # Re-featurize exactly as retrain_models.py did, so row order and the
    # kept-molecule set match the deposited fingerprint matrix.
    X, mols, keep, bitinfos = [], [], [], []
    for i, smi in enumerate(tr.ids):
        fp, m, bi = fingerprint_with_bitinfo(smi)
        if fp is None:
            continue
        X.append(fp)
        mols.append(m)
        keep.append(i)
        bitinfos.append(bi)
    X = np.vstack(X)
    keep = np.array(keep)

    # Confirm we reproduced the deposit before drawing any conclusion from it.
    deposited = np.load(MODELS / "training_fingerprints.npy")
    reproduces = X.shape == deposited.shape and bool((X == deposited).all())

    y = tr.y[keep, ti].astype(int)
    w = tr.w[keep, ti]
    valid = w > 0  # TOX21 is sparsely labelled; w == 0 means "not measured"

    # joblib.load unpickles; these checkpoints are the ones our own
    # retrain_models.py wrote into this repo, not third-party downloads.
    rf = joblib.load(MODELS / "checkpoints" / f"{TASK}_rf.joblib")
    imp = rf.feature_importances_
    order = np.argsort(imp)[::-1][:TOP_N]

    n_act = int(y[valid].sum())
    n_ina = int((~y[valid].astype(bool)).sum())

    out_bits = []
    for bit in order:
        col = X[:, bit].astype(bool)
        on_valid = col & valid
        a_on = int(y[on_valid].sum())
        i_on = int(on_valid.sum() - a_on)
        rate_on = a_on / on_valid.sum() if on_valid.sum() else 0.0
        off_valid = (~col) & valid
        a_off = int(y[off_valid].sum())
        rate_off = a_off / off_valid.sum() if off_valid.sum() else 0.0

        # Which substructures actually set this bit, across the training set.
        envs = Counter()
        for m, bi in zip(mols, bitinfos):
            if bit in bi:
                for atom_idx, rad in bi[bit]:
                    s = env_smiles(m, atom_idx, rad)
                    if s:
                        envs[s] += 1

        out_bits.append(
            {
                "bit": int(bit),
                "gini_importance": round(float(imp[bit]), 5),
                "n_molecules_with_bit": int(col.sum()),
                "actives_with_bit": a_on,
                "inactives_with_bit": i_on,
                "active_rate_bit_set": round(rate_on, 4),
                "active_rate_bit_unset": round(rate_off, 4),
                "enrichment_vs_unset": (
                    round(rate_on / rate_off, 2) if rate_off > 0 else None
                ),
                "n_distinct_environments": len(envs),
                "top_environments": [
                    {"smiles": s, "count": c} for s, c in envs.most_common(3)
                ],
            }
        )

    result = {
        "task": TASK,
        "task_auc_roc": json.load(io.open(MODELS / "metrics.json", encoding="utf-8"))[
            "per_task"
        ][TASK]["auc_roc"],
        "featurization": {"type": "ECFP4", "radius": RADIUS, "n_bits": N_BITS},
        "reproduces_deposited_fingerprints": reproduces,
        "training_set": {
            "n_molecules_featurized": int(X.shape[0]),
            "n_labelled_for_task": int(valid.sum()),
            "n_active": n_act,
            "n_inactive": n_ina,
            "base_active_rate": round(n_act / max(int(valid.sum()), 1), 4),
        },
        "caveats": [
            "Gini importance is direction-agnostic; direction comes from the "
            "enrichment columns, not the importance.",
            "An ECFP4 bit is a hashed atom environment and can collide; "
            "n_distinct_environments reports the collision count.",
            "Importances are from the Random Forest only. The deployed "
            "prediction averages RF and Gradient Boosting.",
        ],
        "top_bits": out_bits,
    }

    io.open(HERE / "r2_ecfp_bit_substructures.json", "w", encoding="utf-8").write(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
