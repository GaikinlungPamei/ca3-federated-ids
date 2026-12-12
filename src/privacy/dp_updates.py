"""Differential privacy for the federated study.

Option A - site-level, central (DP-FedAvg, McMahan et al. 2018): each client update Delta_i is clipped to norm C, the
server takes the EQUAL-weight mean and adds N(0, (z*C/K)^2 I). Guarantee: (eps, delta) for adding / removing one whole
client (site), RDP accountant over R rounds with full participation. Only defined for fixed equal weights: with
data-dependent weights (CA3, median, trimmed) the sensitivity is not C/K (see dp_feasibility.md), so those methods are
not given an option-A guarantee.

Option B - window-level, local DP-SGD inside every client: the privacy unit is one traffic WINDOW (one graph of
`group_size` rows, hence also any single flow inside it). Each local step Poisson-samples windows with rate q, clips
every window's gradient to C, sums, adds N(0, (z*C)^2 I) and divides by the expected batch size q*n. Guarantee per
client against the curious server and other clients, RDP accountant for the subsampled Gaussian over all local steps of
all rounds. Aggregation is post-processing, so CA3 / median / any rule keeps the guarantee.
"""
from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------- accounting (Google dp-accounting, RDP)
def epsilon(noise_multiplier: float, steps: int, sample_rate: float = 1.0, delta: float = 1e-5) -> float:
    """(eps at delta) of `steps` compositions of the (Poisson-subsampled, if sample_rate < 1) Gaussian mechanism."""
    import dp_accounting as dpa
    acc = dpa.rdp.RdpAccountant()
    ev = dpa.GaussianDpEvent(noise_multiplier)
    if sample_rate < 1.0:
        ev = dpa.PoissonSampledDpEvent(sample_rate, ev)
    acc.compose(dpa.SelfComposedDpEvent(ev, int(steps)))
    return float(acc.get_epsilon(delta))


def noise_for_epsilon(target_eps: float, steps: int, sample_rate: float = 1.0, delta: float = 1e-5) -> float:
    """Smallest noise multiplier z (to ~0.1%) whose epsilon is <= target (bisection on log z)."""
    if np.isinf(target_eps):
        return 0.0
    lo, hi = 1e-2, 1e3
    for _ in range(80):
        mid = float(np.sqrt(lo * hi))
        if epsilon(mid, steps, sample_rate, delta) > target_eps:
            lo = mid
        else:
            hi = mid
    return hi


# ---------------------------------------------------------------- option A: central DP-FedAvg
def clip_update(delta: np.ndarray, clip: float) -> np.ndarray:
    n = float(np.linalg.norm(delta))
    return delta * min(1.0, clip / max(n, 1e-12))


def add_noise(vec: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    return vec + rng.normal(0.0, std, vec.shape)


def central_dp_mean(W: np.ndarray, w_global: np.ndarray, clip: float, z: float,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Option A aggregation: theta_g + mean_i clip(Delta_i) + N(0, (z C / K)^2). Returns (new_global, equal weights)."""
    K = len(W)
    D = np.stack([clip_update(W[i] - w_global, clip) for i in range(K)])
    mean = D.mean(0)
    if z > 0:
        mean = add_noise(mean, z * clip / K, rng)
    return (w_global + mean).astype(np.float32), np.full(K, 1.0 / K)


# ---------------------------------------------------------------- option B: window-level DP-SGD
def dp_sgd_epoch(model, graphs, opt, weights, clip: float, z: float, q: float, rng: np.random.Generator,
                 device="cpu") -> tuple[float, int]:
    """One local epoch of DP-SGD over this client's windows (graphs). Number of steps = round(1/q) so that each window
    is used once per epoch in expectation. Returns (mean loss of sampled windows, steps taken)."""
    import torch
    import torch.nn.functional as F
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    w = weights.to(device); n = len(graphs); steps = max(1, int(round(1.0 / q)))
    losses = []
    for _ in range(steps):
        sel = np.flatnonzero(rng.random(n) < q)                     # Poisson sampling of windows
        total = [torch.zeros_like(p) for p in params]
        for i in sel:
            g = graphs[i].to(device)
            model.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(g.x, g.edge_index), g.y, weight=w)
            loss.backward()
            norm = torch.sqrt(sum((p.grad ** 2).sum() for p in params))
            scale = min(1.0, clip / (float(norm) + 1e-12))            # per-window clipping
            for t, p in zip(total, params):
                t.add_(p.grad, alpha=scale)
            losses.append(float(loss))
        exp_b = q * n                                               # divide by EXPECTED batch size (Opacus convention)
        gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(2**31)))
        for p, t in zip(params, total):
            noise = torch.normal(0.0, z * clip, size=t.shape, generator=gen).to(device) if z > 0 else 0.0
            p.grad = (t + noise) / exp_b
        opt.step()
    return (float(np.mean(losses)) if losses else float("nan")), steps
