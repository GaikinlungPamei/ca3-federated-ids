"""Guards for the natural (host-based) partition and partition stats; the Dirichlet tests are in test_partition.py."""
import numpy as np
import pytest

from src.data.partition import dirichlet_partition, natural_partition, partition_stats


def _hosts(n=6000, seed=0):
    r = np.random.default_rng(seed)
    return r.choice([f"10.0.0.{i}" for i in range(30)], n, p=np.r_[[0.2, 0.15, 0.1], np.full(27, 0.55 / 27)]).astype(object)


def test_natural_partition_keeps_each_host_at_one_client_and_is_seeded():
    src = _hosts()
    a = natural_partition(src, 10, seed=1); b = natural_partition(src, 10, seed=1)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    owner = {}
    for k, p in enumerate(a):
        for h in set(src[p]): assert owner.setdefault(h, k) == k            # host never split across clients
    allidx = np.concatenate(a); assert len(allidx) == len(src) == len(np.unique(allidx))


def test_natural_partition_needs_enough_hosts():
    with pytest.raises(ValueError):
        natural_partition(np.array(["a", "b"], dtype=object), 10)


def test_partition_stats_T_matches_counts():
    y = np.array([0, 0, 1, 2, 0, 1]); parts = [np.array([0, 1, 2]), np.array([3, 4, 5])]
    s = partition_stats(parts, y, 3)
    assert s[0]["n_attack"] == 1 and np.isclose(s[0]["T"], 1 / 3, atol=1e-4) and s[1]["class_counts"] == [1, 1, 1]


def test_dirichlet_on_graph_scale_labels_reproducible():
    y = np.random.default_rng(0).integers(0, 10, 50_000)
    a = dirichlet_partition(y, 10, 0.1, seed=4); b = dirichlet_partition(y, 10, 0.1, seed=4)
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
