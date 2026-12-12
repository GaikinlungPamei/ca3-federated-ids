from pathlib import Path

import numpy as np
import pytest

from src.data.leakage import assert_no_leakage, leaky_columns

ROOT = Path(__file__).resolve().parents[1]


def test_ip_time_label_columns_are_flagged():
    cols = ["src_ip", "duration", "frame.time", "ip.src_host", "Attack_type", "src_bytes", "tcp.checksum"]
    assert set(leaky_columns(cols)) == {"src_ip", "frame.time", "ip.src_host", "Attack_type", "tcp.checksum"}
    with pytest.raises(ValueError):
        assert_no_leakage(cols)


# test_scaler_fit_on_train_only lives in tests/test_preprocess_split.py


@pytest.mark.parametrize("name", ["ton_iot", "edge_iiotset"])
def test_processed_splits_are_disjoint_and_identity_free(name):
    """Integration check on the real processed data (skipped if scripts/prepare_dataset.py has not been run):
    no raw row appears in two splits, and no identity column made it into the feature names."""
    d = ROOT / "data/processed" / name
    if not (d / "train.npz").exists():
        pytest.skip("processed data not present")
    S = {s: np.load(d / f"{s}.npz") for s in ("train", "val", "test")}
    ids = [set(S[s]["row_id"].tolist()) for s in S]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    names = [str(n) for n in S["train"]["feature_names"]]
    assert_no_leakage([n.split("=")[0] for n in names if "__" not in n])
    assert S["train"]["X"].shape[1] == S["test"]["X"].shape[1] == len(names)
