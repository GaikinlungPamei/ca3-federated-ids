"""Malicious-client behaviours for the torch/GAT federated loop.
The NumPy simulator (src/fl/simulate.py) keeps its own inline versions; this module is the shared
implementation for simulate_torch.py. Attackers are chosen from the SEED only, identical for every method.

Update attacks (applied to the client's parameter vector after local training):
  scale      theta_k <- theta_g + factor * (theta_k - theta_g)     model-replacement style (Bagdasaryan et al. 2020)
  sign_flip  theta_k <- theta_g - factor * (theta_k - theta_g)     pushes the global model the wrong way
  noise      theta_k <- theta_g + N(0, s^2), s = ||Delta_k|| / sqrt(P) * factor   random update of honest-like norm
Data / metadata attacks (applied before or around training):
  labelflip  the client's training labels are replaced by uniformly random classes
  lie_T      the client reports n_attack = 0.99 * n (claims nearly all its traffic is attack -> games T)
  lie_n      the client reports 10 x its real n (games Q and FedAvg's n_i weighting)
  lie_counts the client reports n rows for EVERY class (games CA3-ctx's per-class head weights)
Combined:
  adaptive   size-consistent liar against CA3-v5: reports LIE_FACTOR x its n (and n_attack, class counts) AND sends
             theta_g - sqrt(LIE_FACTOR) * Delta_k, a sign-flipped update stretched to the length the square-root
             size law predicts for LIE_FACTOR x the data, so it passes CA3-v5's size-consistency test
"""
from __future__ import annotations

import numpy as np

UPDATE_ATTACKS = {"scale", "sign_flip", "noise", "adaptive"}
DATA_ATTACKS = {"labelflip"}
META_ATTACKS = {"lie_T", "lie_n", "lie_counts", "adaptive"}
LIE_FACTOR = 10.0           # size inflation of the adaptive attacker (same 10x as lie_n)


def pick_malicious(n_clients: int, fraction: float = 0.2, seed: int = 0) -> list[int]:
    """round(fraction * K) attacker ids from the seed alone (never from the method), at least 1 if fraction > 0."""
    m = int(round(fraction * n_clients))
    if fraction > 0:
        m = max(1, m)
    rng = np.random.default_rng(10_000 + seed)
    return sorted(rng.choice(n_clients, size=m, replace=False).tolist())


def apply_update_attack(mode: str, w_global: np.ndarray, w_client: np.ndarray, factor: float = 10.0,
                        rng: np.random.Generator | None = None) -> np.ndarray:
    d = w_client - w_global
    if mode == "scale":
        return (w_global + factor * d).astype(np.float32)
    if mode == "sign_flip":
        return (w_global - factor * d).astype(np.float32)
    if mode == "adaptive":                   # ignores `factor`: the stretch is tied to the size lie, not to the config
        return (w_global - np.sqrt(LIE_FACTOR) * d).astype(np.float32)
    if mode == "noise":
        rng = rng or np.random.default_rng(0)
        s = np.linalg.norm(d) / np.sqrt(d.size) * factor
        return (w_global + rng.normal(0.0, s, d.size)).astype(np.float32)
    raise ValueError(mode)


def flip_labels(y: np.ndarray, n_classes: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n_classes, len(y)).astype(y.dtype)


def reported_metadata(mode: str | None, n: int, n_attack: int) -> tuple[float, float]:
    """What the client SENDS as (n_i, n_attack_i); honest unless a metadata attack is active."""
    if mode == "lie_T":
        return float(n), 0.99 * n
    if mode == "lie_n":
        return 10.0 * n, 10.0 * n_attack
    if mode == "adaptive":
        return LIE_FACTOR * n, LIE_FACTOR * n_attack
    return float(n), float(n_attack)


def reported_class_counts(mode: str | None, counts: np.ndarray) -> np.ndarray:
    """Per-class counts the client SENDS (only used by CA3-ctx). lie_counts: claim all n rows for every class."""
    counts = np.asarray(counts, float)
    if mode == "lie_counts":
        return np.full_like(counts, counts.sum())
    if mode == "lie_n":
        return 10.0 * counts
    if mode == "adaptive":
        return LIE_FACTOR * counts
    return counts
