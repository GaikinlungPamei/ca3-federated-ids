"""Raw flow/packet records -> same cleaning + TRAIN-fitted transform -> windows (graphs) -> GAT -> class + confidence.
Used by the demo app, which is not part of this repository.

Grouping at inference:
  "sequential" (default for live use): consecutive windows of `group_size` records in arrival order, i.e. what a
               sensor sees in one time slice. Training used random groups (no usable time in our CSVs), so
               this is a documented train/serve difference.
  "random":    the training/evaluation grouping (seeded shuffle) - used to reproduce offline test predictions.
Not applied at inference: the Edge-IIoTset DDoS_UDP column-shift repair needs the label to know which rows
are broken; it fixes that dataset's CSV export and is not needed for correctly formatted traffic.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import load_dataset_spec
from src.serve.export import verify_bundle

# preferred bundles, newest first: the final-seed CA3-v4 model (s53_scaling, K = 10, seed 300), then the dev model
DEFAULT_BUNDLES = ("models/v1_final_ton_ca3v4", "models/v0_dev_ton_fedavg")


def default_model_dir(root, env: str | None = None) -> Path:
    """Model bundle the API and dashboard load: $IOTFL_MODEL_DIR if set, else the first DEFAULT_BUNDLES entry that exists."""
    if env:
        return Path(env)
    root = Path(root)
    for rel in DEFAULT_BUNDLES:
        if (root / rel).exists():
            return root / rel
    return root / DEFAULT_BUNDLES[-1]


def load_model(model_dir):
    import torch
    from src.fl.simulate_torch import DEFAULTS, make_model
    model_dir = Path(model_dir)
    if not verify_bundle(model_dir):
        raise RuntimeError(f"integrity check failed for {model_dir} (SHA256SUMS mismatch)")
    meta = json.loads((model_dir / "model.json").read_text())
    T = json.loads((model_dir / "transformer.json").read_text())
    cfg = {**DEFAULTS, "model": meta["model"], "hidden": meta["hidden"], "heads": meta["heads"], "dropout": meta["dropout"]}
    model = make_model(cfg, meta["in_dim"], len(meta["classes"]), 0)
    model.load_state_dict(torch.load(model_dir / "model.pt", weights_only=True))
    model.eval()
    return model, meta, T


def prepare(df: pd.DataFrame, meta: dict, T: dict):
    """Raw string-typed rows -> (X, src, dst). Labels are optional (absent in live traffic)."""
    from src.data.preprocess import transform
    spec = load_dataset_spec(meta["dataset"])
    df = df.copy()
    if spec.label_col not in df.columns:
        df[spec.label_col] = spec.classes[0]                    # placeholder: transform() needs the column
    P = transform(df, spec, T)
    return P.X, P.meta["src"], P.meta["dst"], (P.y if "label_given" in df.attrs else None)


def predict_frame(df: pd.DataFrame, model, meta: dict, T: dict, grouping: str = "sequential", seed: int = 0,
                  device: str = "cpu") -> pd.DataFrame:
    import torch
    from src.data.graph_build import build_graphs, flow_host_edges, knn_edges
    X, src, dst, _ = prepare(df, meta, T)
    n = len(X); gs = meta["group_size"]
    if grouping == "random":
        graphs = build_graphs(X, np.zeros(n, int), src, dst, kind=meta["graph"], group_size=gs, k=meta["k_neigh"], seed=seed)
        groups = [g.row.numpy() for g in graphs]
    else:
        from torch_geometric.data import Data
        groups = [np.arange(i, min(i + gs, n)) for i in range(0, n, gs)]
        graphs = []
        for gi, idx in enumerate(groups):
            e = (flow_host_edges(src[idx], dst[idx], meta["k_neigh"], seed + gi) if meta["graph"] == "flow_host"
                 else knn_edges(X[idx], meta["k_neigh"]))
            graphs.append(Data(x=torch.from_numpy(X[idx]), edge_index=torch.from_numpy(e)))
    prob = np.zeros((n, len(meta["classes"])), np.float32)
    with torch.no_grad():
        for g, idx in zip(graphs, groups):
            prob[idx] = torch.softmax(model(g.x.to(device), g.edge_index.to(device)), 1).cpu().numpy()
    pred = prob.argmax(1)
    return pd.DataFrame({"pred": [meta["classes"][i] for i in pred], "pred_id": pred, "confidence": prob.max(1),
                         "is_attack": pred > 0})


def predict_csv(path, model_dir, grouping: str = "sequential", max_rows: int | None = None) -> pd.DataFrame:
    model, meta, T = load_model(model_dir)
    df = pd.read_csv(path, dtype=str, low_memory=False, nrows=max_rows)
    return predict_frame(df, model, meta, T, grouping)
