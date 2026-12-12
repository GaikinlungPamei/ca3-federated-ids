"""Shared torch training utilities for graph node classification (GAT, MLP control). Used by centralized training
(a Phase-I script, not included) and by federated clients (src/fl/client.py), so both train identically.

Loss: cross-entropy with class weights computed from the data the caller passes in (a client passes ITS OWN rows:
a global class prior would leak information across clients). Weights = inverse frequency, normalised to mean 1 over
present classes, clipped to [0.1, 10]; absent classes get weight 0 (their logits are still trained as negatives).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F


def class_weights(y: np.ndarray, n_classes: int, clip: float = 10.0) -> torch.Tensor:
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = np.where(cnt > 0, cnt.sum() / np.maximum(cnt, 1), 0.0)
    present = cnt > 0
    w[present] = w[present] / w[present].mean()
    w[present] = np.clip(w[present], 1.0 / clip, clip)
    return torch.tensor(w, dtype=torch.float32)


def make_loader(graphs, batch_graphs: int = 4, shuffle: bool = False, seed: int = 0):
    from torch_geometric.loader import DataLoader
    g = torch.Generator(); g.manual_seed(seed)
    return DataLoader(graphs, batch_size=batch_graphs, shuffle=shuffle, generator=g if shuffle else None)


def train_epoch(model, loader, opt, weights: torch.Tensor, device="cpu", mu: float = 0.0, global_params=None) -> float:
    """One pass over the loader. mu > 0 adds the FedProx proximal term (mu/2)||theta - theta_global||^2."""
    model.train(); total, n = 0.0, 0
    w = weights.to(device)
    for b in loader:
        b = b.to(device)
        opt.zero_grad(set_to_none=True)
        out = model(b.x, b.edge_index)
        loss = F.cross_entropy(out, b.y, weight=w)
        if mu > 0 and global_params is not None:
            loss = loss + 0.5 * mu * sum(((p - g) ** 2).sum() for p, g in zip(model.parameters(), global_params))
        loss.backward()
        opt.step()
        total += float(loss) * b.num_nodes; n += b.num_nodes
    return total / max(n, 1)


@torch.no_grad()
def predict(model, graphs, device="cpu", batch_graphs: int = 8):
    """Return (y_true, y_pred) concatenated over all nodes of the given graphs."""
    model.eval(); ys, ps = [], []
    for b in make_loader(graphs, batch_graphs):
        b = b.to(device)
        ps.append(model(b.x, b.edge_index).argmax(1).cpu()); ys.append(b.y.cpu())
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def fit(model, train_graphs, val_graphs, n_classes: int, epochs: int = 30, lr: float = 1e-3, weight_decay: float = 1e-5,
        patience: int = 5, batch_graphs: int = 4, seed: int = 0, device="cpu", log=None, on_epoch=None):
    """Early stopping on VALIDATION macro-F1. Returns (best_state_dict, history). `on_epoch(epoch, state)` lets the
    caller checkpoint to Drive every epoch (Colab disconnects)."""
    from src.eval.metrics import report
    y_tr = torch.cat([g.y for g in train_graphs]).numpy()
    wts = class_weights(y_tr, n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loader = make_loader(train_graphs, batch_graphs, shuffle=True, seed=seed)
    best, best_f1, bad, hist = None, -1.0, 0, []
    for ep in range(1, epochs + 1):
        loss = train_epoch(model, loader, opt, wts, device)
        yv, pv = predict(model, val_graphs, device)
        r = report(yv, pv, n_classes)
        hist.append({"epoch": ep, "train_loss": round(loss, 5), "val_macro_f1": round(float(r["macro_f1"]), 5),
                     "val_acc": round(float(r["acc"]), 5), "val_benign_fpr": round(float(r["benign_fpr"]), 5)})
        if log: log(hist[-1])
        if r["macro_f1"] > best_f1 + 1e-4:
            best_f1, best, bad = r["macro_f1"], copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if on_epoch: on_epoch(ep, model.state_dict())
        if bad >= patience:
            break
    return best, hist


def n_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))
