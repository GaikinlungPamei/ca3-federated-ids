"""Flower Strategy adapter (Flower 1.39 Message API, verified against the installed package 2026-10-13).

`AggregatorStrategy` subclasses flwr.serverapp.strategy.FedAvg and overrides ONLY the parameter aggregation:
replies -> (W[K,P], n_i[K], n_attack_i[K]) -> src.fl.aggregators.aggregate(method, ...) -> new global ArrayRecord.
So CA3 and every baseline run through the exact same pure function as in the in-house simulator; nothing is
reimplemented here. Client metadata travels in each reply's MetricRecord ("num-examples", "n-attack").
"""
from __future__ import annotations

import numpy as np
from flwr.app import ArrayRecord, MetricRecord
from flwr.serverapp.strategy import FedAvg

from src.fl.aggregators import aggregate


def arrays_to_vec(rec: ArrayRecord) -> tuple[np.ndarray, list]:
    """Flatten an ArrayRecord in key order (same order every round), remembering shapes to rebuild it."""
    keys = list(rec.keys())
    arrs = rec.to_numpy_ndarrays()
    spec = [(k, a.shape) for k, a in zip(keys, arrs)]
    return np.concatenate([a.ravel() for a in arrs]).astype(np.float32), spec


def vec_to_arrays(vec: np.ndarray, spec: list) -> ArrayRecord:
    """Rebuild an ArrayRecord with the ORIGINAL state_dict keys, so clients can load_state_dict() it directly."""
    import torch
    out, i = {}, 0
    for key, shape in spec:
        n = int(np.prod(shape)) if shape else 1
        out[key] = torch.from_numpy(vec[i:i + n].reshape(shape).astype(np.float32).copy()); i += n
    return ArrayRecord(torch_state_dict=out)


class AggregatorStrategy(FedAvg):
    """FedAvg's client sampling / messaging + our aggregation rule. Logs the weights of every round."""

    def __init__(self, method: str = "fedavg_n", hp: dict | None = None, **kw):
        super().__init__(**kw)
        self.method, self.hp = method, hp or {}
        self._global: np.ndarray | None = None
        self._spec: list | None = None
        self.weight_log: list[list[float]] = []

    def configure_train(self, server_round, arrays, config, grid):
        self._global, self._spec = arrays_to_vec(arrays)          # theta_t, needed by delta-based CA3 signals
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            return None, None
        W, n, a = [], [], []
        for msg in sorted(valid, key=lambda m: int(next(iter(m.content.metric_records.values()))["partition-id"])):
            rec = next(iter(msg.content.array_records.values()))
            met = next(iter(msg.content.metric_records.values()))
            W.append(arrays_to_vec(rec)[0]); n.append(float(met["num-examples"])); a.append(float(met["n-attack"]))
        new, w = aggregate(self.method, np.stack(W), self._global, np.array(n), np.array(a), self.hp)
        self.weight_log.append(np.round(w, 4).tolist())
        metrics = self.train_metrics_aggr_fn([m.content for m in valid], self.weighted_by_key)
        return vec_to_arrays(new, self._spec), metrics
