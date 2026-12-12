"""Cleaning and train-only feature fitting.

Pipeline order (Architecture invariants 4-6):
    clean()  : drop classes -> repair shifted rows -> validate labels -> exact dedup        (row counts logged)
    split    : src/data/split.py (feature-vector groups never cross splits)
    fit_transform_train(): column typing, imputation, scaling, one-hot fitted on TRAIN ONLY
    transform(): applies the frozen train transformer to val / test
IPs, ports, timestamps and free text never become features; endpoints are kept in `meta` for graph edges only.
"""
from __future__ import annotations

import ipaddress
import json

import numpy as np
import pandas as pd

from src.common.schemas import DatasetSpec, ProcessedSplit
from src.data.leakage import DENY_EXACT, assert_no_leakage

LABEL_COLS = {"label", "type", "Attack_label", "Attack_type"}
TRIVIAL = {"", "0", "0.0", "-", "nan", "None"}
SPECIAL = r"['\"<>;%=()]"          # characters typical of injection / XSS payloads (identity-free content stats)


# ---------------------------------------------------------------- cleaning
def _valid_ip(s) -> bool:
    try:
        return ipaddress.ip_address(str(s).strip()) != ipaddress.ip_address("0.0.0.0")
    except ValueError:
        return False


def endpoints(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """Endpoint strings for graph edges; '' where the row has no valid IP (e.g. ARP packets)."""
    if col is None:
        return np.full(len(df), "", dtype=object)
    s = df[col].astype(str).str.strip()
    return np.where(s.map(_valid_ip), s, "").astype(object)


def repair_shift_right(df: pd.DataFrame, spec: DatasetSpec, log: dict, min_valid: float = 0.99) -> pd.DataFrame:
    """Rows of the listed classes were exported one column to the LEFT (Edge-IIoTset DDoS_UDP). Repair = move
    every feature value one column right; the first column (frame.time) becomes NaN and the last value (constant
    padding) is discarded. Refuses to repair if, afterwards, < min_valid of both endpoints are valid IPs."""
    if not spec.repair_shift_right_1:
        return df
    feat = [c for c in df.columns if c not in LABEL_COLS]
    m = df[spec.label_col].isin(spec.repair_shift_right_1).to_numpy()
    if not m.any():
        return df
    vals = df.loc[m, feat].to_numpy(dtype=object)
    shifted = np.column_stack([np.full(m.sum(), np.nan, dtype=object), vals[:, :-1]])
    out = df.copy()
    out.loc[m, feat] = shifted
    ok = np.mean([_valid_ip(a) and _valid_ip(b) for a, b in zip(out.loc[m, spec.src_col], out.loc[m, spec.dst_col])])
    if ok < min_valid:
        raise ValueError(f"shift repair failed validation: only {ok:.3f} valid endpoints")
    log["repaired_rows"] = int(m.sum()); log["repaired_valid_endpoint_share"] = round(float(ok), 4)
    return out


def clean(df: pd.DataFrame, spec: DatasetSpec) -> tuple[pd.DataFrame, dict]:
    """Return the cleaned frame (string-typed, original columns) and a log of row counts after each step."""
    log = {"raw_rows": int(len(df)), "raw_class_counts": df[spec.label_col].value_counts().to_dict()}
    df = df[~df[spec.label_col].isin(spec.drop_classes)]
    log["after_drop_classes"] = int(len(df)); log["dropped_classes"] = list(spec.drop_classes)
    df = repair_shift_right(df, spec, log)
    unknown = set(df[spec.label_col].unique()) - set(spec.classes)
    if unknown:
        raise ValueError(f"labels not in configs/datasets/{spec.name}.yaml classes: {sorted(unknown)}")
    df = df.drop_duplicates()                                   # exact duplicates (all columns) BEFORE splitting
    log["after_exact_dedup"] = int(len(df))
    df = df.reset_index(drop=True)
    log["clean_class_counts"] = df[spec.label_col].value_counts().to_dict()
    return df, log


def labels(df: pd.DataFrame, spec: DatasetSpec) -> np.ndarray:
    return df[spec.label_col].map({c: i for i, c in enumerate(spec.classes)}).to_numpy(np.int64)


def candidate_columns(df: pd.DataFrame, spec: DatasetSpec) -> list[str]:
    """Columns allowed to become features: everything except identity, time, free text, labels and drop_cols."""
    banned = DENY_EXACT | LABEL_COLS | set(spec.drop_cols) | {spec.label_col}
    banned |= {c for c in (spec.src_col, spec.dst_col, spec.time_col) if c}
    return [c for c in df.columns if c not in banned]


def presence_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """0/1 flag 'this deny-listed field is non-empty' (e.g. a TCP or UDP port exists = protocol information).
    The VALUE (which port) never reaches the model."""
    return pd.DataFrame({f"{c}__present": (~df[c].fillna("").astype(str).str.strip().isin(TRIVIAL)).astype(float)
                         for c in cols}, index=df.index)


def derived_features(df: pd.DataFrame, text_cols: list[str], presence_cols: list[str]) -> pd.DataFrame:
    parts = [f(df, cols) for f, cols in ((text_features, text_cols), (presence_features, presence_cols)) if cols]
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)


def text_features(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Identity-free content statistics of free-text columns: length and number of injection-typical characters.
    The raw strings (URIs, payloads, host names) never reach the model."""
    out = {}
    for c in cols:
        s = df[c].fillna("").astype(str)
        triv = s.str.strip().isin(TRIVIAL)
        out[f"{c}__len"] = s.str.len().where(~triv, 0).astype(float)
        out[f"{c}__special"] = s.str.count(SPECIAL).where(~triv, 0).astype(float)
    return pd.DataFrame(out, index=df.index)


# ---------------------------------------------------------------- train-only fitting
def _slog(x: np.ndarray) -> np.ndarray:
    """Signed log1p: tames heavy-tailed byte/packet counts before z-scoring; monotone, keeps sign."""
    return np.sign(x) * np.log1p(np.abs(x))


def fit_transform_train(train_df: pd.DataFrame, spec: DatasetSpec, max_cat: int = 20, max_card: int = 50,
                        clip: float = 10.0) -> tuple[ProcessedSplit, dict]:
    """Decide column types and fit imputation / scaling / one-hot on TRAIN rows only. Returns the processed train
    split and a JSON-serialisable transformer that transform() applies unchanged to val / test."""
    cand = candidate_columns(train_df, spec)
    raw = train_df[cand]
    num = raw.apply(pd.to_numeric, errors="coerce")
    present = raw.apply(lambda col: col.notna() & ~col.astype(str).str.strip().isin({"", "nan"}))
    failed = (num.isna() & present).mean()                            # share of values that are not numbers
    cat_cols = [c for c in cand if failed[c] > 0.01]                  # >1% non-numeric strings -> categorical
    num_cols = [c for c in cand if c not in cat_cols]
    card = {c: int(raw[c].astype(str).nunique()) for c in cat_cols}
    high_card = [c for c in cat_cols if card[c] > max_card]          # e.g. hashes: dropped, logged
    cat_cols = [c for c in cat_cols if c not in high_card]
    numf = num[num_cols]
    numf = pd.concat([numf, derived_features(train_df, spec.text_len_cols, spec.presence_cols)], axis=1)
    V = _slog(numf.to_numpy(np.float64))
    med = np.nanmedian(V, axis=0); med = np.where(np.isnan(med), 0.0, med)
    V = np.where(np.isnan(V), med, V)
    mu, sd = V.mean(0), V.std(0)
    keep = sd > 1e-12                                                 # constant on TRAIN -> dropped (E12)
    cats = {}
    for c in cat_cols:
        vc = train_df[c].astype(str).value_counts()
        cats[c] = vc.index[:max_cat].tolist()
    T = {"dataset": spec.name, "num_cols": [c for c, k in zip(numf.columns, keep) if k],
         "num_median": med[keep].tolist(), "num_mean": mu[keep].tolist(), "num_std": sd[keep].tolist(),
         "cat_cols": cat_cols, "cat_levels": cats, "dropped_constant": [c for c, k in zip(numf.columns, keep) if not k],
         "dropped_high_cardinality": {c: card[c] for c in high_card}, "clip": clip,
         "text_len_cols": list(spec.text_len_cols), "presence_cols": list(spec.presence_cols),
         "fitted_on_rows": int(len(train_df))}
    return transform(train_df, spec, T), T


def transform(df: pd.DataFrame, spec: DatasetSpec, T: dict) -> ProcessedSplit:
    """Apply a frozen train transformer. Unknown categories map to '<other>'; non-numeric values in numeric
    columns become NaN and are imputed with the TRAIN median."""
    parts, names = [], []
    numf = df[[c for c in T["num_cols"] if c in df.columns]].apply(pd.to_numeric, errors="coerce")
    numf = pd.concat([numf, derived_features(df, T["text_len_cols"], T.get("presence_cols", []))], axis=1)
    numf = numf.reindex(columns=T["num_cols"])
    V = _slog(numf.to_numpy(np.float64))
    med = np.asarray(T["num_median"]); V = np.where(np.isnan(V), med, V)
    Z = np.clip((V - np.asarray(T["num_mean"])) / np.asarray(T["num_std"]), -T["clip"], T["clip"])
    parts.append(Z); names += T["num_cols"]
    for c in T["cat_cols"]:
        lev = T["cat_levels"][c]
        s = df[c].astype(str).where(df[c].astype(str).isin(lev), "<other>")
        oh = np.stack([(s == v).to_numpy() for v in lev + ["<other>"]], 1).astype(np.float64)
        parts.append(oh); names += [f"{c}={v}" for v in lev + ["<other>"]]
    X = np.concatenate(parts, 1).astype(np.float32)
    # invariant 5, checked on every call (derived `col__len/__special` content statistics are allowed by design)
    assert_no_leakage([n.split("=")[0] for n in names if "__" not in n])
    meta = {"src": endpoints(df, spec.src_col), "dst": endpoints(df, spec.dst_col), "row_id": df.index.to_numpy()}
    return ProcessedSplit(X=X, y=labels(df, spec), meta=meta, feature_names=names)


def save_transformer(T: dict, path) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(T, fh, indent=1)
