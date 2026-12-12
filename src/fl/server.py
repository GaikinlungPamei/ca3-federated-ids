"""Server-side evaluation and round logging. Pooled val/test evaluation is a SIMULATION convenience (a real
server has no data); the mean of client-local test metrics is also reported because it is closer to real FL."""
from __future__ import annotations

import numpy as np

from src.eval.metrics import rare_class_recall, report
from src.fl.params import unflatten
from src.models.torch_train import predict


def evaluate_global(model, w: np.ndarray, spec, graphs, n_classes: int, train_counts=None, device="cpu") -> dict:
    unflatten(model, w, spec)
    y, p = predict(model, graphs, device)
    r = report(y, p, n_classes)
    if train_counts is not None:
        r["rare_recall"] = rare_class_recall(r["recall"], train_counts)
    return {k: (float(v) if not isinstance(v, list) else v) for k, v in r.items()}


def attacker_weight_mass(weights: np.ndarray, malicious: list[int]) -> float:
    """Total aggregation weight given to malicious clients in a round. Computed by the LOGGER from the experiment's
    bookkeeping; the aggregator itself never sees who is malicious (invariant 7)."""
    return float(np.asarray(weights)[malicious].sum()) if malicious else 0.0


def weight_entropy(weights: np.ndarray) -> float:
    """Normalised entropy of the weights: 1 = uniform, 0 = one client takes everything (collapse diagnostic)."""
    w = np.asarray(weights, float); w = w[w > 0]
    return float(-(w * np.log(w)).sum() / np.log(len(weights))) if len(weights) > 1 else 1.0
