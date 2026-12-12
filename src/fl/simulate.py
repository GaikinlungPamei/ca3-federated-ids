"""Federated simulation loop (single process, NumPy). One call = one (method, seed, hyperparams) run."""
import time
import numpy as np

from src.data.partition import dirichlet_partition
from src.eval.metrics import report
from src.fl.aggregators import aggregate
from src.models.mlp_np import MLP, local_train


def load(path):
    d = np.load(path); return {k: d[k] for k in d.files}


def run(D, method, seed=0, rounds=20, n_clients=10, alpha_dir=0.5, local_epochs=1, lr=0.05, mu=0.0,
        hp=None, poison=None, size_sigma=1.0, log=False):
    """poison: None | {"clients":[ids], "mode":"labelflip"|"lie_T"}. Data/partition depend ONLY on seed,
    so all methods see the identical federation (fair comparison)."""
    hp = hp or {}
    Xtr, ytr = D["Xtr"], D["ytr"]
    parts = dirichlet_partition(ytr, n_clients, alpha_dir, size_sigma, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    model = MLP(Xtr.shape[1], 8, seed=seed); w = model.w.copy()
    cy = [ytr[p].copy() for p in parts]
    pc = set(poison["clients"]) if poison else set()
    if poison and poison["mode"] == "labelflip":          # corrupt labels of malicious clients
        for k in pc: cy[k] = rng.integers(0, 8, len(cy[k]))
    n_i = np.array([len(p) for p in parts], float)
    att = np.array([(cy[k] > 0).sum() for k in range(n_clients)], float)
    if poison and poison["mode"] == "lie_T":              # claim ~all traffic is attack
        for k in pc: att[k] = 0.99 * n_i[k]
    hist = []
    for t in range(rounds):
        W = np.stack([local_train(model, w, Xtr[parts[k]], cy[k], local_epochs, lr, mu=mu, rng=rng, w_global=w)
                      for k in range(n_clients)])
        if poison and poison["mode"] == "scale":          # model-replacement style: exaggerate update
            for k in pc: W[k] = w + 10 * (W[k] - w)
        w, wt = aggregate(method, W, w, n_i, att, hp)
        r = report(D["yva"], model.predict(w, D["Xva"]))
        hist.append({"round": t + 1, "val_macro_f1": r["macro_f1"], "val_acc": r["acc"], "weights": wt.tolist()})
        if log: print(t + 1, round(r["macro_f1"], 4), np.round(wt, 2).tolist(), flush=True)
    rt = report(D["yte"], model.predict(w, D["Xte"])); rv = report(D["yva"], model.predict(w, D["Xva"]))
    return {"test": rt, "val": rv, "hist": hist, "n_i": n_i.tolist(), "T": (att / n_i).tolist()}
