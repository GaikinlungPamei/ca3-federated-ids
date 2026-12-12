"""Load YAML configs with a simple override merge (no Hydra)."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(*paths) -> dict:
    """load_config("configs/base.yaml", "configs/experiments/ca3_compare.yaml") -> merged dict."""
    cfg = {}
    for p in paths:
        cfg = deep_merge(cfg, yaml.safe_load((ROOT / p).read_text()) or {})
    return cfg


def load_dataset_spec(name: str):
    from src.common.schemas import DatasetSpec
    d = yaml.safe_load((ROOT / f"configs/datasets/{name}.yaml").read_text())
    return DatasetSpec(**{k: d[k] for k in DatasetSpec.__dataclass_fields__ if k in d})
