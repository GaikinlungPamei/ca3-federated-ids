"""Guards for src/data/graph_build.py."""
import numpy as np
import pytest

from src.data.graph_build import build_graphs, flow_host_edges, knn_edges, make_groups

pytest.importorskip("torch_geometric")


def test_groups_are_random_not_file_order_and_cover_all_rows():
    g = make_groups(2000, 512, seed=0)
    allidx = np.concatenate(g)
    assert np.array_equal(np.sort(allidx), np.arange(2000))                   # every row exactly once
    assert not np.array_equal(g[0], np.arange(len(g[0])))                      # not contiguous file order
    assert all(np.array_equal(a, b) for a, b in zip(g, make_groups(2000, 512, seed=0)))   # seeded


def test_tiny_tail_group_is_merged_without_losing_rows():
    for n in (600, 530, 1100):                                                  # tails of 88, 18 and 76 rows
        g = make_groups(n, 512, seed=0)
        assert np.array_equal(np.sort(np.concatenate(g)), np.arange(n))
        assert all(len(x) >= 512 // 4 for x in g)


def test_degree_cap_respected_on_flood_host():
    n = 5000                                                                    # one flood host: 5000 rows
    src = np.array(["10.0.0.1"] * n, dtype=object); dst = np.array([f"10.1.{i % 250}.{i % 7}" for i in range(n)], dtype=object)
    e = flow_host_edges(src, dst, k=10, seed=0)
    deg = np.bincount(e[0], minlength=n)
    assert deg.max() <= 2 * 10                                                  # <= 2*ceil(k/2) per touched host
    assert e.shape[1] < n * 25                                                  # nowhere near n^2


def test_no_self_loops_no_duplicates_symmetric():
    rng = np.random.default_rng(0)
    src = rng.choice(["a", "b", "c", ""], 300).astype(object); dst = rng.choice(["x", "y", "a", ""], 300).astype(object)
    e = flow_host_edges(src, dst, k=6, seed=1)
    assert (e[0] != e[1]).all()
    assert e.shape[1] == np.unique(e, axis=1).shape[1]
    s = set(map(tuple, e.T.tolist())); assert all((b, a) in s for a, b in s)
    no_ip = np.flatnonzero((src == "") & (dst == ""))
    assert not np.isin(e, no_ip).any()                                          # rows without hosts stay isolated


def test_edges_only_between_rows_sharing_a_host():
    src = np.array(["h1", "h1", "h2", "h3"], dtype=object); dst = np.array(["s", "t", "s", "u"], dtype=object)
    e = flow_host_edges(src, dst, k=10, seed=0)
    pairs = set(map(tuple, e.T.tolist()))
    assert (0, 1) in pairs and (0, 2) in pairs and not any(3 in p for p in pairs)


def test_knn_edges_degree_and_nearest():
    X = np.array([[0.0], [0.1], [5.0], [5.1], [10.0]])
    e = knn_edges(X, k=1)
    pairs = set(map(tuple, e.T.tolist()))
    assert (0, 1) in pairs and (2, 3) in pairs and (0, 4) not in pairs


def test_build_graphs_y_matches_nodes_and_no_cross_split_rows():
    rng = np.random.default_rng(0)
    n = 1200; X = rng.standard_normal((n, 5)).astype(np.float32); y = rng.integers(0, 3, n)
    src = rng.choice(["a", "b", "c"], n).astype(object); dst = rng.choice(["x", "y"], n).astype(object)
    for kind in ["flow_host", "knn", "none"]:
        G = build_graphs(X, y, src, dst, kind=kind, group_size=256, k=4, seed=0, split="val")
        assert sum(g.num_nodes for g in G) == n
        rows = np.concatenate([g.row.numpy() for g in G]); assert np.array_equal(np.sort(rows), np.arange(n))
        for g in G:
            assert g.y.shape[0] == g.x.shape[0] == g.num_nodes and g.split == "val"
            assert g.edge_index.numel() == 0 or g.edge_index.max() < g.num_nodes   # edges stay inside the group
            assert g.n_attack == int((g.y > 0).sum())
