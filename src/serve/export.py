"""Export a trained federated global model as a self-contained, versioned bundle.

models/<name>/
  model.pt          torch state_dict (float tensors only)
  model.json        everything needed to rebuild + use it: model type and widths, graph settings, classes,
                    feature names, dataset, the FL run (suite, method, seed, config hash) it came from
  transformer.json  the TRAIN-fitted preprocessing (copied from data/processed/<dataset>/)
  SHA256SUMS        integrity hashes of the three files (model integrity)

State_dict + JSON instead of TorchScript/ONNX: PyG message passing (GATv2Conv) is not reliably scriptable on
torch 2.14 / Python 3.14 (torch.jit.script is deprecated there), so the bundle is rebuilt in Python by load_model().
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from src.common.config import ROOT


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def export_fl_model(cfg: dict, seed: int, ckpt: Path, out_dir: Path, source: dict | None = None) -> Path:
    import torch
    from src.fl.params import flatten, unflatten
    from src.fl.simulate_torch import DEFAULTS, make_model
    cfg = {**DEFAULTS, **cfg}
    D = np.load(ROOT / f"data/processed/{cfg['dataset']}/train.npz")
    classes = [str(c) for c in D["classes"]]; feats = [str(f) for f in D["feature_names"]]
    model = make_model(cfg, D["X"].shape[1], len(classes), seed)
    _, spec = flatten(model)
    with np.load(ckpt) as z:
        unflatten(model, z["w"], spec); rounds_done = int(z["round"])
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    meta = {"model": cfg["model"], "hidden": cfg["hidden"], "heads": cfg["heads"], "dropout": cfg["dropout"],
            "graph": cfg["graph"], "group_size": cfg["group_size"], "k_neigh": cfg["k_neigh"], "dataset": cfg["dataset"],
            "classes": classes, "feature_names": feats, "in_dim": int(D["X"].shape[1]), "rounds_trained": rounds_done,
            "source": source or {}, "fl_config": {k: v for k, v in cfg.items() if k not in ("device",)}}
    (out_dir / "model.json").write_text(json.dumps(meta, indent=1, default=str))
    shutil.copy(ROOT / f"data/processed/{cfg['dataset']}/transformer.json", out_dir / "transformer.json")
    (out_dir / "SHA256SUMS").write_text("".join(f"{_sha(out_dir / f)}  {f}\n" for f in ("model.pt", "model.json", "transformer.json")))
    return out_dir


def verify_bundle(model_dir: Path) -> bool:
    """Refuse to serve a bundle whose files do not match SHA256SUMS (tampering / partial copy)."""
    model_dir = Path(model_dir)
    for line in (model_dir / "SHA256SUMS").read_text().splitlines():
        h, f = line.split("  ")
        if _sha(model_dir / f) != h:
            return False
    return True
