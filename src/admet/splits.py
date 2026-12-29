"""Scaffold-cluster splitting that mirrors the challenge's Taylor-Butina scheme."""

from __future__ import annotations

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import AllChem
from rdkit.ML.Cluster import Butina


def morgan_fingerprints(smiles: list[str], radius: int = 2, n_bits: int = 2048):
    fps = []
    for smi in smiles:
        mol = AllChem.MolFromSmiles(smi) if smi else None
        if mol is None:
            fps.append(None)
            continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
    return fps


def cluster_indices(fps, similarity_cutoff: float = 0.35) -> list[list[int]]:
    """Taylor-Butina clusters using 1 - Tanimoto as distance.

    Invalid/empty SMILES each become a singleton cluster.
    """
    valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
    clusters: list[list[int]] = []
    if valid_idx:
        # Condensed lower-triangular distance matrix.
        dists: list[float] = []
        for i in range(1, len(valid_idx)):
            sims = DataStructs.BulkTanimotoSimilarity(
                fps[valid_idx[i]], [fps[j] for j in valid_idx[:i]]
            )
            dists.extend(1.0 - np.asarray(sims))
        raw = Butina.ClusterData(
            dists, len(valid_idx), 1.0 - similarity_cutoff, isDistData=True
        )
        clusters = [[valid_idx[j] for j in cluster] for cluster in raw]
    clustered = {i for c in clusters for i in c}
    for i, fp in enumerate(fps):
        if fp is None and i not in clustered:
            clusters.append([i])
    return clusters


def assign_folds(
    clusters: list[list[int]], n_folds: int, seed: int = 42
) -> np.ndarray:
    """Greedy Taylor-Butina fold assignment: biggest clusters first, then balance."""
    rng = np.random.default_rng(seed)
    order = sorted(range(len(clusters)), key=lambda c: len(clusters[c]), reverse=True)
    # Shuffle within equal-size runs for deterministic tie-breaking.
    sizes = [len(clusters[c]) for c in order]
    i = 0
    while i < len(order):
        j = i
        while j < len(order) and sizes[j] == sizes[i]:
            j += 1
        block = order[i:j]
        rng.shuffle(block)
        order[i:j] = block
        i = j

    fold_of = np.full(sum(len(c) for c in clusters), -1, dtype=int)
    loads = [0] * n_folds
    for c in order:
        target = int(np.argmin(loads))
        for idx in clusters[c]:
            fold_of[idx] = target
        loads[target] += len(clusters[c])
    return fold_of


def scaffold_folds(smiles: list[str], cfg, seed: int | None = None) -> np.ndarray:
    split = cfg.split
    fps = morgan_fingerprints(smiles, int(split.radius), int(split.n_bits))
    clusters = cluster_indices(fps, float(split.similarity_cutoff))
    return assign_folds(clusters, int(split.n_folds), int(seed if seed is not None else cfg.project.seed))


def train_val_split(fold_of: np.ndarray, val_fold: int, n_folds: int):
    train_idx = np.where(fold_of != val_fold)[0]
    val_idx = np.where(fold_of == val_fold)[0]
    return train_idx, val_idx
