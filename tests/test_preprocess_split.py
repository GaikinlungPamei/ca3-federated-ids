"""Guards: cleaning rules, train-only fitting, group split. Synthetic frames only (no raw data needed)."""
import numpy as np
import pandas as pd
import pytest

from src.common.schemas import DatasetSpec
from src.data.preprocess import clean, fit_transform_train, transform
from src.data.split import feature_groups, split_rows

SPEC = DatasetSpec(name="toy", label_col="type", classes=["normal", "ddos", "scan"], src_col="src_ip",
                   dst_col="dst_ip", drop_cols=[], drop_classes=["mitm"], repair_shift_right_1=[],
                   text_len_cols=["http_uri"])


def _toy(n=3000, seed=0):
    r = np.random.default_rng(seed)
    y = r.choice(SPEC.classes, n, p=[0.5, 0.3, 0.2])
    df = pd.DataFrame({
        "src_ip": [f"10.0.0.{i % 7 + 1}" for i in range(n)], "src_port": r.integers(1, 65535, n).astype(str),
        "dst_ip": [f"10.0.1.{i % 5 + 1}" for i in range(n)],
        "duration": np.round(r.exponential(2, n), 1).astype(str), "src_bytes": r.integers(0, 10, n).astype(str),
        "proto": r.choice(["tcp", "udp", "icmp"], n), "http_uri": r.choice(["-", "/a?id=1' OR 1=1", "/index"], n),
        "type": y})
    return df


def test_clean_drops_classes_and_exact_duplicates_and_logs_counts():
    df = _toy()
    df = pd.concat([df, df.iloc[:10], df.iloc[:5].assign(type="mitm")], ignore_index=True)
    out, log = clean(df, SPEC)
    assert "mitm" not in set(out["type"])
    assert log["raw_rows"] == 3015 and log["after_drop_classes"] == 3010
    assert log["after_exact_dedup"] == len(out) and not out.duplicated().any()


def test_unknown_label_raises():
    with pytest.raises(ValueError):
        clean(_toy().assign(type="weird"), SPEC)


def test_shift_repair_restores_endpoints():
    # Real Edge-IIoTset layout: [frame.time, ip.src_host, ip.dst_host, ..., padding]; the export bug moved every
    # value of a DDoS_UDP row one column LEFT (frame.time lost). Repair must undo exactly that.
    spec = DatasetSpec(**{**SPEC.__dict__, "repair_shift_right_1": ["ddos"], "drop_classes": [], "text_len_cols": []})
    n = 200; r = np.random.default_rng(0)
    good = pd.DataFrame({"frame_time": ["2021 10:00:00"] * n, "src_ip": [f"10.9.{i % 200}.1" for i in range(n)],
                         "dst_ip": ["192.168.0.128"] * n, "udp.port": r.integers(1, 9999, n).astype(str),
                         "pad": ["0.0"] * n, "type": r.choice(["normal", "ddos"], n)})
    bad = good.copy(); m = (bad["type"] == "ddos").to_numpy(); cols = list(good.columns[:-1])
    v = good.loc[m, cols].to_numpy(dtype=object)
    bad.loc[m, cols] = np.column_stack([v[:, 1:], np.full(m.sum(), "0.0", dtype=object)])
    out, log = clean(bad, spec)
    assert log["repaired_rows"] == m.sum() and log["repaired_valid_endpoint_share"] == 1.0
    fixed = out[out["type"] == "ddos"]
    assert (fixed["dst_ip"] == "192.168.0.128").all() and fixed["frame_time"].isna().all()


def test_scaler_fit_on_train_only():
    df, _ = clean(_toy(), SPEC)
    tr, te = df.iloc[:2000], df.iloc[2000:].copy()
    te["duration"] = (pd.to_numeric(te["duration"]) * 100).astype(str)          # shift test distribution
    P_tr, T = fit_transform_train(tr, SPEC)
    P_te = transform(te, SPEC, T)
    j = T["num_cols"].index("duration")
    d = pd.to_numeric(tr["duration"]).to_numpy()
    assert np.isclose(T["num_mean"][j], np.mean(np.sign(d) * np.log1p(np.abs(d))))   # train statistics only
    assert abs(P_tr.X[:, j].mean()) < 1e-6 and P_te.X[:, j].mean() > 1.0           # test is NOT re-centred


def test_no_identity_columns_in_features():
    df, _ = clean(_toy(), SPEC)
    P, T = fit_transform_train(df, SPEC)
    names = set(P.feature_names)
    assert not names & {"src_ip", "dst_ip", "src_port", "http_uri"}
    assert {"http_uri__len", "http_uri__special"} <= names                      # derived content stats only
    assert any(n.startswith("proto=") for n in names)                           # one-hot categorical
    assert (P.meta["src"] != "").all()


def _where(parts, n):
    w = np.empty(n, int)
    for s, idx in enumerate(parts): w[idx] = s
    return w


def test_group_split_strict_mode_never_splits_identical_vectors_and_is_seeded():
    df, _ = clean(_toy(4000), SPEC)
    g = feature_groups(df, SPEC)
    a = split_rows(df, SPEC, seed=1, signature_frac=None); b = split_rows(df, SPEC, seed=1, signature_frac=None)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    assert pd.Series(_where(a, len(df))).groupby(g).nunique().max() == 1      # no group in two splits
    assert sum(len(i) for i in a) == len(df)


def test_hybrid_split_keeps_rare_vectors_together_and_hits_ratios():
    df, _ = clean(_toy(4000), SPEC)
    df = pd.concat([df] + [df.iloc[[7]]] * 3, ignore_index=True)              # one rare vector repeated 4x
    df.loc[len(df) - 3:, "src_ip"] = ["10.0.0.99", "10.0.0.98", "10.0.0.97"]  # not exact duplicates
    g = feature_groups(df, SPEC)
    parts = split_rows(df, SPEC, seed=2)
    w = _where(parts, len(df)); y = df["type"].to_numpy()
    size = np.bincount(g)[g]; cls_n = pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    rare = size <= 0.01 * cls_n
    assert pd.Series(w[rare]).groupby(g[rare]).nunique().max() == 1           # rare vectors never cross splits
    frac = np.array([len(i) for i in parts]) / len(df)
    assert np.allclose(frac, [0.7, 0.15, 0.15], atol=0.02)


def test_host_split_keeps_test_hosts_out_of_train_and_val():
    from src.data.split import host_split
    df, _ = clean(_toy(3000), SPEC)
    tr, va, te = host_split(df, SPEC, ["10.0.0.1", "10.0.0.2"], seed=0)
    src = df["src_ip"].to_numpy()
    assert set(src[te]) == {"10.0.0.1", "10.0.0.2"}
    assert not set(src[tr]) & {"10.0.0.1", "10.0.0.2"} and not set(src[va]) & {"10.0.0.1", "10.0.0.2"}
    assert len(tr) + len(va) + len(te) == len(df) and len(va) > 0
