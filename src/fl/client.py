"""Local training on one client's graphs. The client trains the CURRENT global model on its own graphs only and
returns a flat parameter vector; data, labels and graphs never leave this function (ClientUpdate carries params +
two integers). Class weights come from the client's OWN label counts (no global prior leaks to clients)."""
from __future__ import annotations

import numpy as np
import torch

from src.fl.params import flatten, unflatten
from src.models.torch_train import class_weights, make_loader, train_epoch


def local_train(model, w_global: np.ndarray, spec, graphs, n_classes: int, epochs: int = 1, lr: float = 1e-3,
                mu: float = 0.0, batch_graphs: int = 2, seed: int = 0, device="cpu", dp: dict | None = None,
                stats: dict | None = None) -> tuple[np.ndarray, float]:
    """Return (theta_k as float32 vector, mean train loss). A fresh Adam state per round (standard in FL simulation:
    optimiser state is not shared with the server). mu > 0 = FedProx proximal term toward theta_global."""
    torch.manual_seed(seed)
    unflatten(model, w_global, spec)
    model.to(device)
    gp = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
    y = torch.cat([g.y for g in graphs]).numpy()
    wts = class_weights(y, n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss = 0.0
    if dp and dp.get("mode") == "dpsgd":                          # window-level DP-SGD (DP option B)
        from src.privacy.dp_updates import dp_sgd_epoch
        rng = np.random.default_rng(seed)
        wts = torch.ones(n_classes)        # label-count class weights are data-dependent and NOT covered by the accountant
        q = min(1.0, dp.get("batch_windows", 8) / max(len(graphs), 1))
        for e in range(epochs):
            loss, steps = dp_sgd_epoch(model, graphs, opt, wts, dp["clip"], dp["z"], q, rng, device)
            if stats is not None:
                stats["steps"] = stats.get("steps", 0) + steps; stats["q"] = q
        vec, _ = flatten(model)
        return vec, loss
    for e in range(epochs):
        loss = train_epoch(model, make_loader(graphs, batch_graphs, shuffle=True, seed=seed * 100 + e), opt, wts,
                           device, mu=mu, global_params=gp)
    vec, _ = flatten(model)
    return vec, loss
