"""Read raw CSVs per dataset (configs/datasets/<name>.yaml). Everything is read as STRING first: several files mix
numbers and text in one column (data audit), and parsing per column later keeps the cleaning explicit and logged.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import ROOT, load_dataset_spec


def raw_path(dataset: str, full: bool = False) -> Path:
    import yaml
    cfg = yaml.safe_load((ROOT / f"configs/datasets/{dataset}.yaml").read_text())
    return ROOT / cfg["raw_full" if full else "raw_dev"]


def load_raw(dataset: str, path: str | Path | None = None, max_rows: int | None = None,
             cap_per_class: int | None = None, seed: int = 0, chunksize: int = 100_000) -> pd.DataFrame:
    """Read a raw CSV as strings. With cap_per_class, stream the file in chunks and keep at most that many rows
    per label (uniform random via a per-row random key, seeded) so a 2.2M-row file never sits in memory whole.
    Rare classes stay complete."""
    spec = load_dataset_spec(dataset)
    path = Path(path) if path else raw_path(dataset)
    if cap_per_class is None:
        return pd.read_csv(path, dtype=str, low_memory=False, nrows=max_rows)
    rng = np.random.default_rng(seed)
    keep: dict[str, pd.DataFrame] = {}
    for ch in pd.read_csv(path, dtype=str, low_memory=False, chunksize=chunksize, nrows=max_rows):
        ch = ch.assign(_key=rng.random(len(ch)))
        for lab, g in ch.groupby(spec.label_col):
            cur = pd.concat([keep[lab], g]) if lab in keep else g
            keep[lab] = cur.nsmallest(cap_per_class, "_key")          # reservoir by smallest random key
    out = pd.concat(keep.values()).sort_index().drop(columns="_key")
    return out.reset_index(drop=True)
