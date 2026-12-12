"""Train/val/test split. Rows are split BEFORE graphs are built.

Why groups: on ToN-IoT 55.6% of rows repeat another row's (features, label) once identity columns are removed.
A plain random split would put identical vectors in train and test and inflate scores. So every set of
rows with an identical allowed-feature vector is one GROUP, and a group is never split across train/val/test.

Algorithm (greedy stratified group split, deterministic from the seed):
    1. groups = hash of the allowed feature columns (same columns that may become features)
    2. visit groups largest-first (seeded shuffle among equal sizes)
    3. put each group into the split whose row count for the group's majority class is furthest BELOW its target
       (ratio x class total). Large groups are placed first, small groups then fill the quotas precisely.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.schemas import DatasetSpec
from src.data.preprocess import candidate_columns, labels


def feature_groups(df: pd.DataFrame, spec: DatasetSpec) -> np.ndarray:
    """Group id per row: rows with identical allowed-feature values (as strings) share an id."""
    cols = candidate_columns(df, spec)
    h = pd.util.hash_pandas_object(df[cols].astype(str), index=False).to_numpy()
    return pd.factorize(h)[0]


def split_rows(df: pd.DataFrame, spec: DatasetSpec, ratios=(0.70, 0.15, 0.15), seed: int = 0,
               group_by_features: bool = True, signature_frac: float = 0.01) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx, test_idx) as positional index arrays into df.
    Hybrid rule: a feature vector that makes up more than `signature_frac` of its class's rows is a recurring
    SIGNATURE (e.g. Edge-IIoTset DDoS_ICMP is one vector repeated 14,090 times); its rows are spread over the splits
    like ordinary rows. All other identical vectors stay together, so rare vectors cannot be memorised across splits."""
    y = labels(df, spec); n_cls = int(y.max()) + 1
    g = feature_groups(df, spec) if group_by_features else np.arange(len(df))
    rng = np.random.default_rng(seed)
    if group_by_features and signature_frac is not None:
        size = np.bincount(g)[g]; cls_n = np.bincount(y, minlength=n_cls)[y]
        sig = size > signature_frac * cls_n
        g = np.where(sig, g.max() + 1 + np.arange(len(g)), g)          # signature rows become singleton groups
    gid, inv, size = np.unique(g, return_inverse=True, return_counts=True)
    # majority class of each group (groups with conflicting labels are rare: the data audit found 169 on ToN-IoT)
    maj = np.zeros(len(gid), dtype=np.int64)
    cnt = np.zeros((len(gid), n_cls), dtype=np.int64)
    np.add.at(cnt, (inv, y), 1); maj = cnt.argmax(1)
    target = np.outer(np.bincount(y, minlength=n_cls), np.asarray(ratios))     # (class, split) target rows
    filled = np.zeros_like(target, dtype=float)
    order = np.lexsort((rng.random(len(gid)), -size))                           # largest first, seeded ties
    assign = np.empty(len(gid), dtype=np.int64)
    for k in order:
        c = maj[k]
        deficit = (target[c] - filled[c]) / np.maximum(target[c], 1)           # relative gap to quota
        s = int(np.argmax(deficit))
        assign[k] = s; filled[:, s] += cnt[k]
    row_split = assign[inv]
    return tuple(np.flatnonzero(row_split == s) for s in range(3))


def seen_vector_share(df: pd.DataFrame, spec: DatasetSpec, parts) -> dict:
    """Share of val / test rows whose exact allowed-feature vector also occurs in train (transparency metric:
    high values mean the test set partly measures recognition of known packet/flow types, not generalisation)."""
    g = feature_groups(df, spec); tr = set(g[parts[0]])
    return {name: round(float(np.isin(g[idx], list(tr)).mean()), 4) for name, idx in zip(("val", "test"), parts[1:])}


def split_report(y: np.ndarray, parts, classes) -> dict:
    """Per-class row counts per split, for the prep log."""
    return {name: dict(zip(classes, np.bincount(y[idx], minlength=len(classes)).tolist()))
            for name, idx in zip(("train", "val", "test"), parts)}


def host_split(df: pd.DataFrame, spec: DatasetSpec, test_hosts: list[str], val_frac: float = 0.15,
               seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unseen-host evaluation (leakage check for graph A): every row whose SOURCE host is in `test_hosts` goes to
    test; the remaining rows are split into train / val with the usual hybrid group split. No source host appears on
    both sides, so a model cannot profit from having seen an attacker machine during training."""
    src = df[spec.src_col].astype(str).str.strip().to_numpy()
    te = np.flatnonzero(np.isin(src, list(test_hosts)))
    rest = np.flatnonzero(~np.isin(src, list(test_hosts)))
    tr_r, va_r, _ = split_rows(df.iloc[rest], spec, ratios=(1.0 - val_frac, val_frac, 0.0), seed=seed)
    return rest[tr_r], rest[va_r], te
