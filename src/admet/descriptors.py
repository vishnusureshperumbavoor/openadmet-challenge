"""RDKit descriptor + Morgan-fingerprint featurisation for the baseline model."""

from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# A compact, robust descriptor set. Every call is guarded, so a descriptor that
# fails on an odd molecule becomes NaN (LightGBM handles NaN natively).
DESCRIPTOR_FUNCS = [
    ("MolWt", Descriptors.MolWt),
    ("MolLogP", Descriptors.MolLogP),
    ("TPSA", rdMolDescriptors.CalcTPSA),
    ("NumHDonors", rdMolDescriptors.CalcNumHBD),
    ("NumHAcceptors", rdMolDescriptors.CalcNumHBA),
    ("NumRotatableBonds", rdMolDescriptors.CalcNumRotatableBonds),
    ("RingCount", rdMolDescriptors.CalcNumRings),
    ("NumAromaticRings", rdMolDescriptors.CalcNumAromaticRings),
    ("NumAliphaticRings", rdMolDescriptors.CalcNumAliphaticRings),
    ("NumSaturatedRings", rdMolDescriptors.CalcNumSaturatedRings),
    ("FractionCSP3", rdMolDescriptors.CalcFractionCSP3),
    ("NumHeteroatoms", rdMolDescriptors.CalcNumHeteroatoms),
    ("HeavyAtomCount", lambda m: m.GetNumHeavyAtoms()),
    ("LabuteASA", rdMolDescriptors.CalcLabuteASA),
    ("HallKierAlpha", rdMolDescriptors.CalcHallKierAlpha),
    ("Kappa1", rdMolDescriptors.CalcKappa1),
    ("Kappa2", rdMolDescriptors.CalcKappa2),
    ("Kappa3", rdMolDescriptors.CalcKappa3),
    ("Chi0v", rdMolDescriptors.CalcChi0v),
    ("Chi1v", rdMolDescriptors.CalcChi1v),
    ("BertzCT", Descriptors.BertzCT),
    ("BalabanJ", Descriptors.BalabanJ),
    ("NumAmideBonds", rdMolDescriptors.CalcNumAmideBonds),
    ("NumStereocenters", rdMolDescriptors.CalcNumAtomStereoCenters),
]


def _descriptors(mol) -> np.ndarray:
    vals = []
    for _, fn in DESCRIPTOR_FUNCS:
        try:
            vals.append(float(fn(mol)))
        except Exception:
            vals.append(np.nan)
    arr = np.asarray(vals, dtype=np.float32)
    arr[~np.isfinite(arr)] = np.nan
    return arr


def featurize(
    smiles: list[str], radius: int = 2, n_bits: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """Return (features, valid_positions).

    Rows whose SMILES cannot be parsed are skipped; ``valid_positions`` gives
    their indices in the input list so callers can align labels.
    """
    rows: list[np.ndarray] = []
    valid: list[int] = []
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
        if mol is None:
            continue
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits)
        bits = np.zeros((n_bits,), dtype=np.float32)
        DataStructs.ConvertToNumpyArray(fp, bits)
        rows.append(np.concatenate([bits, _descriptors(mol)]))
        valid.append(i)
    if not rows:
        return np.empty((0, n_bits + len(DESCRIPTOR_FUNCS)), dtype=np.float32), np.empty(0, dtype=int)
    return np.vstack(rows), np.asarray(valid, dtype=int)
