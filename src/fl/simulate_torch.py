"""Federated round loop for torch models (GATv2 / MLP control). Mirrors the NumPy loop
(src/fl/simulate.py) and calls the SAME aggregators.aggregate(), so every rule is tested identically.

One call = one run = (config, seed). Fairness invariant: the partition, the malicious clients, flipped labels, the
client graphs and the eval graphs depend ONLY on the seed and the data settings, never on the aggregation method.

Round t:
    for each client k:  theta_k = local_train(theta_t, graphs_k)      (FedProx if mu > 0; seeds from (seed, t, k))
                        malicious k: scale / sign_flip / noise update, or lie about (n, n_attack)
    theta_{t+1}, w = aggregate(method, stack(theta_k), theta_t, n_reported, n_attack_reported, hp)
    log val metrics on pooled val graphs, the weights, attacker weight mass, weight entropy
    checkpoint (theta_{t+1}, t, history) -> a Colab disconnect loses at most one round
At the end: test ONCE (pooled test graphs + mean of client-local test sets).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from src.common.config import ROOT
from src.data.graph_build import build_graphs
from src.data.partition import dirichlet_partition, natural_partition
from src.fl.aggregators import aggregate, ca3_v6_scores
from src.fl.attacks import (DATA_ATTACKS, META_ATTACKS, UPDATE_ATTACKS, apply_update_attack, flip_labels,
                            pick_malicious, reported_class_counts, reported_metadata)
from src.fl.client import local_train
from src.fl.params import flatten
from src.fl.server import attacker_weight_mass, evaluate_global, weight_entropy

DEFAULTS = dict(dataset="ton_iot", model="gat_res", graph="flow_host",
                partition="dirichlet", alpha_dir=0.5,
                n_clients=10, rounds=20, local_epochs=2, lr=3e-3, batch_graphs=1,   # validation-selected
                group_size=512, k_neigh=10,
                hidden=64, heads=4, dropout=0.3, mu=0.0, method="fedavg_n", hp={}, attack=None, attack_frac=0.2,
                attack_factor=10.0, dp=None, size_sigma=1.0, min_client_rows=300, train_subsample=None,
                checkpoint_every=1, device="cpu")


CTX_METHODS = {"ca3_ctx"}
MEMORY_METHODS = {"ca3_v6"}                # rules whose divergence score is carried from round to round


def head_layout(spec) -> dict:
    """Offsets of the classifier head in the flat parameter vector (models name it head.weight / head.bias)."""
    off, out = 0, {}
    for name, shape, n in spec:
        if name == "head.weight":
            out["head_w"] = (off, shape[0], shape[1])
        elif name == "head.bias":
            out["head_b"] = (off, shape[0])
        off += n
    return out


def cfg_hash(cfg: dict) -> str:
    keep = {k: v for k, v in cfg.items() if k not in ("device", "checkpoint_every", "suite", "name")}
    return hashlib.sha1(json.dumps(keep, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _load(dataset):
    out = {}
    for sp in ("train", "val", "test"):
        D = np.load(ROOT / f"data/processed/{dataset}/{sp}.npz")
        out[sp] = {k: D[k] for k in ("X", "y", "src", "dst")}
        out[sp]["src"] = out[sp]["src"].astype(object); out[sp]["dst"] = out[sp]["dst"].astype(object)
        out["classes"] = [str(c) for c in D["classes"]]
    return out


_CACHE: dict = {}


def _data(dataset):
    if "data" not in _CACHE or _CACHE.get("data_name") != dataset:
        _CACHE.clear(); _CACHE["data"], _CACHE["data_name"] = _load(dataset), dataset
    return _CACHE["data"]


def plan(cfg: dict, seed: int) -> dict:
    """Cheap, method-independent federation plan: which train rows each client holds and who is malicious."""
    D = _data(cfg["dataset"]); tr = D["train"]
    rows = np.arange(len(tr["y"]))
    if cfg["train_subsample"]:                                     # dev speed-up; seeded
        rows = np.sort(np.random.default_rng(seed + 7).choice(rows, cfg["train_subsample"], replace=False))
    y_all = tr["y"][rows]
    if cfg["partition"] == "natural":
        parts = natural_partition(tr["src"][rows], cfg["n_clients"], seed=seed)
    else:
        parts = dirichlet_partition(y_all, cfg["n_clients"], cfg["alpha_dir"], cfg["size_sigma"],
                                    min_size=cfg["min_client_rows"], seed=seed)
    malicious = pick_malicious(cfg["n_clients"], cfg["attack_frac"], seed) if cfg["attack"] else []
    return {"rows": rows, "parts": parts, "malicious": malicious, "C": len(D["classes"]), "classes": D["classes"],
            "train_counts": np.bincount(y_all, minlength=len(D["classes"]))}


def client_data(cfg: dict, seed: int, k: int, P: dict | None = None) -> dict:
    """Client k's graphs and metadata, buildable on its own (Flower clients build ONLY their own data).
    Label flips use a per-client RNG, so client k's data does not depend on the other clients."""
    P = P or plan(cfg, seed); D = _data(cfg["dataset"]); tr = D["train"]; C = P["C"]
    idx = P["rows"][P["parts"][k]]; yk = tr["y"][idx].copy()
    if cfg["attack"] in DATA_ATTACKS and k in P["malicious"]:
        yk = flip_labels(yk, C, np.random.default_rng(seed * 1000 + 2000 + k))
    g = build_graphs(tr["X"][idx], yk, tr["src"][idx], tr["dst"][idx], kind=cfg["graph"],
                     group_size=cfg["group_size"], k=cfg["k_neigh"], seed=seed * 1000 + k, split="train")
    return {"graphs": g, "n": int(len(idx)), "n_attack": int((yk > 0).sum()), "rows": idx,
            "class_counts": np.bincount(tr["y"][idx], minlength=C),      # truth (experimenter only)
            "seen_counts": np.bincount(yk, minlength=C)}                  # what the client believes (flipped if attacked)


def eval_graphs(cfg: dict, split: str) -> list:
    D = _data(cfg["dataset"])
    return build_graphs(D[split]["X"], D[split]["y"], D[split]["src"], D[split]["dst"], kind=cfg["graph"],
                        group_size=cfg["group_size"], k=cfg["k_neigh"], seed=0, split=split)


def federation(cfg: dict, seed: int) -> dict:
    """Everything that must be identical for every method on this seed (cached per worker process)."""
    key = json.dumps([cfg[k] for k in ("dataset", "graph", "partition", "alpha_dir", "n_clients", "group_size",
                                       "k_neigh", "attack", "attack_frac", "size_sigma", "min_client_rows",
                                       "train_subsample")] + [seed], default=str)
    if key in _CACHE:
        return _CACHE[key]
    P = plan(cfg, seed)
    clients = [client_data(cfg, seed, k, P) for k in range(len(P["parts"]))]
    fed = {"clients": clients, "malicious": P["malicious"], "val": eval_graphs(cfg, "val"),
           "test": eval_graphs(cfg, "test"), "C": P["C"], "classes": P["classes"], "train_counts": P["train_counts"],
           "parts": P["parts"]}
    D = _CACHE["data"]
    _CACHE.clear(); _CACHE.update({"data": D, "data_name": cfg["dataset"], key: fed})   # keep 1 federation + data
    return fed


def client_local_tests(cfg: dict, fed: dict, seed: int) -> list:
    """One local test graph set per client. Natural partition: test rows of the client's own source hosts. Dirichlet:
    test rows sampled per class in the client's TRAIN class proportions (size ~ 15/70 of its train rows)."""
    D = _CACHE["data"]; te = D["test"]; rng = np.random.default_rng(seed + 3000)
    out = []
    for k, c in enumerate(fed["clients"]):
        if cfg["partition"] == "natural":
            hosts = set(D["train"]["src"][c["rows"]])
            idx = np.flatnonzero(np.isin(te["src"], list(hosts)))
        else:
            m = max(50, int(round(c["n"] * 15 / 70))); prop = c["class_counts"] / max(c["n"], 1)
            idx = []
            for cl in np.flatnonzero(prop > 0):
                pool = np.flatnonzero(te["y"] == cl); want = min(len(pool), int(round(m * prop[cl])))
                if want: idx.append(rng.choice(pool, want, replace=False))
            idx = np.sort(np.concatenate(idx)) if idx else np.array([], int)
        out.append(build_graphs(te["X"][idx], te["y"][idx], te["src"][idx], te["dst"][idx], kind=cfg["graph"],
                                group_size=cfg["group_size"], k=cfg["k_neigh"], seed=k, split="test") if len(idx) else [])
    return out


def make_model(cfg: dict, in_dim: int, n_classes: int, seed: int):
    import torch
    torch.manual_seed(seed)
    if cfg["model"] in ("gat", "gat_res"):
        from src.models.gat import GAT
        res = cfg["model"] == "gat_res"                               # residual GATv2 + DropEdge 0.5
        return GAT(in_dim, n_classes, hidden=cfg["hidden"], heads=cfg["heads"], dropout=cfg["dropout"],
                   residual=res, drop_edge=0.5 if res else 0.0)
    from src.models.mlp_torch import MLP
    return MLP(in_dim, n_classes, hidden=cfg["hidden"], heads=cfg["heads"], dropout=cfg["dropout"])


def run(cfg_in: dict, seed: int, ckpt_dir: Path | None = None, log=None) -> dict:
    cfg = {**DEFAULTS, **cfg_in}
    import torch
    t0 = time.time()
    fed = federation(cfg, seed)
    C, clients, mal = fed["C"], fed["clients"], fed["malicious"]
    in_dim = clients[0]["graphs"][0].x.shape[1]
    model = make_model(cfg, in_dim, C, seed)
    w, spec = flatten(model)
    start, hist, z_prev = 0, [], None                              # z_prev: CA3-v6 memory, one number per site
    ck = None
    if ckpt_dir:
        ck = Path(ckpt_dir) / f"{cfg_hash(cfg)}_s{seed}.npz"
        if ck.exists():                                            # resume after a disconnect
            with np.load(ck, allow_pickle=False) as z:                # context manager: Windows keeps files locked
                w, start, hist = z["w"].copy(), int(z["round"]), json.loads(str(z["hist"]))
                z_prev = z["z_prev"].copy() if "z_prev" in z.files else None
    K = len(clients)
    n_true = np.array([c["n"] for c in clients], float); a_true = np.array([c["n_attack"] for c in clients], float)
    rep = [reported_metadata(cfg["attack"] if (cfg["attack"] in META_ATTACKS and k in mal) else None,
                             int(n_true[k]), int(a_true[k])) for k in range(K)]
    n_rep = np.array([r[0] for r in rep]); a_rep = np.array([r[1] for r in rep])
    hp = dict(cfg["hp"])
    if cfg["method"] in CTX_METHODS:                               # class-context metadata (CA3-ctx only)
        cnt_rep = np.stack([reported_class_counts(cfg["attack"] if (cfg["attack"] in META_ATTACKS and k in mal) else None,
                                                  clients[k]["seen_counts"]) for k in range(K)])
        hp["ctx"] = {"class_counts": cnt_rep, **head_layout(spec)}
    dp = dict(cfg["dp"]) if cfg["dp"] else None
    if dp and "target_eps" in dp:
        from src.privacy.dp_updates import noise_for_epsilon
        d_ = dp.get("delta", 1e-5)
        if np.isinf(dp["target_eps"]):
            dp["z"] = 0.0
        elif dp["mode"] == "central":
            dp["z"] = noise_for_epsilon(dp["target_eps"], cfg["rounds"], 1.0, d_)
        else:                                                      # DP-SGD: the client needing most noise sets z
            zs = []
            for c in clients:
                q = min(1.0, dp.get("batch_windows", 8) / max(len(c["graphs"]), 1))
                steps = cfg["local_epochs"] * max(1, int(round(1.0 / q))) * cfg["rounds"]
                zs.append(noise_for_epsilon(dp["target_eps"], steps, q, d_))
            dp["z"] = float(max(zs))
    if dp and dp["mode"] == "central" and cfg["method"] != "fedavg_equal":
        raise ValueError("central DP (option A) is defined only for fixed equal weights: use method fedavg_equal")
    dp_stats = [dict() for _ in range(K)]
    for t in range(start, cfg["rounds"]):
        tr0 = time.time(); W = np.empty((K, len(w)), np.float32); losses = []; w_prev = w.copy()
        for k in range(K):
            wk, loss = local_train(model, w, spec, clients[k]["graphs"], C, cfg["local_epochs"], cfg["lr"], cfg["mu"],
                                   cfg["batch_graphs"], seed=seed * 100_000 + t * 100 + k, device=cfg["device"],
                                   dp=dp, stats=dp_stats[k])
            if cfg["attack"] in UPDATE_ATTACKS and k in mal:
                wk = apply_update_attack(cfg["attack"], w, wk, cfg["attack_factor"], np.random.default_rng(seed * 7 + t * 31 + k))
            W[k] = wk; losses.append(loss)
        if dp and dp["mode"] == "central":                         # DP option A: DP-FedAvg replaces aggregation
            from src.privacy.dp_updates import central_dp_mean
            w, wts = central_dp_mean(W, w, dp["clip"], dp["z"], np.random.default_rng(seed * 13 + t))
        else:
            if cfg["method"] in MEMORY_METHODS:                    # aggregate() stays pure: the memory goes in through hp
                hp["z_prev"] = z_prev; z_prev = ca3_v6_scores(W, w, n_rep, hp)
            w, wts = aggregate(cfg["method"], W, w, n_rep, a_rep, hp)
        if not np.all(np.isfinite(w)):
            hist.append({"round": t + 1, "diverged": True}); break
        Dr = W - w_prev; upd = np.linalg.norm(Dr, axis=1)          # client update norms this round (diagnostic)
        ref = np.median(Dr, axis=0)                                 # Phase II diagnostic: cosine with the
        cos_med = np.clip((Dr @ ref) / ((upd + 1e-12) * (np.linalg.norm(ref) + 1e-12)), -1.0, 1.0)  # median update
        rv = evaluate_global(model, w, spec, fed["val"], C, fed["train_counts"], cfg["device"])
        hist.append({"round": t + 1, "val_macro_f1": round(rv["macro_f1"], 5), "val_acc": round(rv["acc"], 5),
                     "val_benign_fpr": round(rv["benign_fpr"], 5), "val_mcc": round(rv["mcc"], 5),
                     "weights": np.round(wts, 4).tolist(), "attacker_mass": round(attacker_weight_mass(wts, mal), 4),
                     "weight_entropy": round(weight_entropy(wts), 4), "train_loss": round(float(np.mean(losses)), 5),
                     "upd_norm_med": round(float(np.median(upd)), 5), "upd_norm_max": round(float(upd.max()), 5),
                     "upd_norms": np.round(upd.astype(float), 5).tolist(),
                     "cos_med": np.round(cos_med.astype(float), 4).tolist(),
                     "bytes_up": int(K * len(w) * 4), "secs": round(time.time() - tr0, 1)})
        if cfg["method"] in MEMORY_METHODS:
            hist[-1]["z_mem"] = np.round(z_prev, 4).tolist()
        if log: log(hist[-1])
        if ck and ((t + 1) % cfg["checkpoint_every"] == 0 or t + 1 == cfg["rounds"]):
            ck.parent.mkdir(parents=True, exist_ok=True)
            tmp = ck.with_suffix(".tmp.npz")
            mem = {"z_prev": z_prev} if cfg["method"] in MEMORY_METHODS else {}
            np.savez(tmp, w=w, round=t + 1, hist=json.dumps(hist), **mem); tmp.replace(ck)   # atomic on the same disk
    diverged = bool(hist and hist[-1].get("diverged"))
    test = evaluate_global(model, w, spec, fed["test"], C, fed["train_counts"], cfg["device"]) if not diverged else None
    val = evaluate_global(model, w, spec, fed["val"], C, fed["train_counts"], cfg["device"]) if not diverged else None
    local = []
    if not diverged:
        for g in client_local_tests(cfg, fed, seed):
            if g:
                local.append(evaluate_global(model, w, spec, g, C, None, cfg["device"])["macro_f1"])
    eps = None
    if dp:
        from src.privacy.dp_updates import epsilon
        rounds_done = len([h for h in hist if not h.get("diverged")])
        if dp["mode"] == "central":
            eps = epsilon(dp["z"], rounds_done, 1.0, dp.get("delta", 1e-5)) if dp["z"] > 0 else float("inf")
        else:                                                      # worst client (most steps / largest q)
            eps = max((epsilon(dp["z"], st["steps"], st["q"], dp.get("delta", 1e-5)) if dp["z"] > 0 and st else float("inf"))
                      for st in dp_stats)
    return {"config": {k: v for k, v in cfg.items() if k != "device"}, "seed": seed, "test": test, "val": val,
            "epsilon": eps, "dp_z": (dp or {}).get("z"),
            "client_local_test_macro_f1_mean": float(np.mean(local)) if local else None,
            "client_local_test_macro_f1": local, "hist": hist, "malicious": mal,
            "n_i": n_true.tolist(), "n_attack_i": a_true.tolist(), "n_reported": n_rep.tolist(),
            "T_reported": (a_rep / n_rep).tolist(), "n_params": int(len(w)), "diverged": diverged,
            "classes": fed["classes"], "secs": round(time.time() - t0, 1)}
