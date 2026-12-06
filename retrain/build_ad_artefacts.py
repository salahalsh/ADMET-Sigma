"""Rebuild the applicability-domain artefacts to the schema the platform reads.

retrain_models.py wrote these with the wrong schema, which would have broken
the AD on every compound:

  * the matrix was stored under the key 'data'; the loader reads
    ``np.load(...)['descriptors']``;
  * the column names were a different set in a different order ('MolLogP',
    'RingCount', 'HeavyAtomCount', 'MolMR'). Inference looks each name up in
    ``_AD_DESCRIPTOR_FUNCS`` and raises on a name it does not know, so 'MolMR'
    alone would have taken out the descriptor and leverage components. This is
    the same class of defect as the 2026-10-03 column-order bug, where a
    heavy-atom count landed in the 0-1 FractionCSP3 column and no compound
    could be IN_DOMAIN.

The functions and their order are imported from the platform rather than
restated, so the two cannot drift apart again.

These artefacts depend only on the training SMILES, not on the fitted models,
so they are rebuilt here instead of by retraining. The deposited arrays are
compared against the recomputed ones, which doubles as a check on whether the
current RDKit reproduces the fingerprints the models were trained on.

  python build_ad_artefacts.py            # compare only
  python build_ad_artefacts.py --apply    # also write into ./staging
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
STAGE = HERE / "staging"
APP = Path(r"D:\myTools\Tool - InsilicoX Project\insilicox_web_app")
DEPOSIT = APP / "admet_x" / "trained_models"
N_BITS, RADIUS = 2048, 2


def platform_descriptors():
    """The platform's own AD descriptor map, in its own column order.

    Imported by file path so Django does not need to be configured;
    applicability_domain.py only needs numpy and RDKit at module level.
    """
    path = APP / "admet_x" / "services" / "applicability_domain.py"
    spec = importlib.util.spec_from_file_location("_ad_mod", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_ad_mod"] = mod
    spec.loader.exec_module(mod)
    return dict(mod._AD_DESCRIPTOR_FUNCS)


def build(smiles, funcs):
    names = list(funcs)
    fps, desc, failed = [], [], []
    for smi in smiles:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            failed.append(smi)
            continue
        fps.append(np.array(AllChem.GetMorganFingerprintAsBitVect(
            m, radius=RADIUS, nBits=N_BITS), dtype=np.int64))
        row = []
        for n in names:
            try:
                row.append(float(funcs[n](m)))
            except Exception:
                row.append(0.0)
        desc.append(row)
    return np.vstack(fps), np.array(desc, dtype=np.float64), names, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()

    funcs = platform_descriptors()
    print("platform AD columns:", ", ".join(funcs))
    ok = True

    for name in ("tox21", "clintox"):
        d, dep = STAGE / name, DEPOSIT / name
        print(f"\n== {name} ==")
        # Before retraining finishes there is no staged SMILES list yet; fall
        # back to the deposit's so the reproducibility comparison can be run
        # ahead of time (the scaffold split is deterministic, so they match).
        src = d / "training_smiles.txt"
        if not src.exists():
            src = dep / "training_smiles.txt"
            print("  not staged yet: comparing the deposit against itself")
            if a.apply:
                print("  refusing to write before retraining has staged its own")
                continue

        smiles = [l for l in src.read_text(encoding="utf-8").split("\n") if l]
        old_smiles = [l for l in (dep / "training_smiles.txt").read_text(
            encoding="utf-8").split("\n") if l]
        same_split = smiles == old_smiles
        print(f"  {len(smiles)} training SMILES; identical to the deposit: {same_split}")
        if not same_split:
            # The scaffold split is deterministic, so this would mean the
            # DeepChem split itself moved and nothing downstream is comparable.
            extra = set(smiles) ^ set(old_smiles)
            print(f"  SPLIT CHANGED: {len(extra)} SMILES differ")
            ok = False

        fps, desc, names, failed = build(smiles, funcs)
        print(f"  built fingerprints {fps.shape} {fps.dtype}, "
              f"descriptors {desc.shape}")
        if failed:
            print(f"  {len(failed)} SMILES failed to parse")

        # Compare against the deposit: same SMILES must give the same arrays
        # unless RDKit's featurisation has changed under us.
        old_fp = np.load(dep / "training_fingerprints.npy")
        # No allow_pickle: both arrays are plain numeric/unicode dtypes.
        z = np.load(dep / "training_descriptors.npz")
        old_desc, old_names = z["descriptors"], [str(x) for x in z["names"]]
        print(f"  deposited names match the platform order: {old_names == names}")
        if same_split and old_fp.shape == fps.shape:
            diff_bits = int((old_fp != fps).sum())
            rows = int((old_fp != fps).any(axis=1).sum())
            print(f"  fingerprints: {diff_bits} differing bits over {rows} compounds")
            if diff_bits:
                print("  -> the current RDKit does NOT reproduce the deposited "
                      "fingerprints; the models were trained on different features")
                ok = False
        if same_split and old_desc.shape == desc.shape:
            close = np.allclose(np.nan_to_num(old_desc), np.nan_to_num(desc),
                                rtol=1e-6, atol=1e-6)
            print(f"  descriptors reproduce the deposit: {close}")
            if not close:
                bad = np.where(~np.isclose(np.nan_to_num(old_desc),
                                           np.nan_to_num(desc),
                                           rtol=1e-6, atol=1e-6).all(axis=0))[0]
                print(f"  columns differing: {[names[i] for i in bad]}")
                ok = False

        if a.apply:
            np.save(d / "training_fingerprints.npy", fps)
            np.savez(d / "training_descriptors.npz", descriptors=desc,
                     names=np.array(names))
            print("  written with keys 'descriptors' and 'names'")

    print("\nRESULT:", "consistent" if ok else "DIFFERENCES FOUND (see above)")
    if not a.apply:
        print("comparison only; pass --apply to write into ./staging")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
