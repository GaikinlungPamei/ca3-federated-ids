"""Graph construction.

Graph A `flow_host`: node = one row (flow / packet); edge between two rows of the SAME group that share an endpoint
host. Degree cap: for each host, its rows are shuffled (seeded) and each row is linked to the next ceil(k/2) rows in
a cycle, so a host with 100k rows gives 100k*ceil(k/2) edges, not 10^10 (risk B3).
Graph C `knn`: within the group, each row links to its k nearest neighbours in feature space (no identity columns).
Groups: seeded random shuffle of the rows of ONE split (and, in FL, of ONE client), cut into groups of `group_size`.
Never file order (risk B4), never across splits (risk B2): callers pass the rows of a single split / client.
"""
from __future__ import annotations

import numpy as np


def make_groups(n_rows: int, group_size: int = 512, seed: int = 0) -> list[np.ndarray]:
    """Seeded random permutation of 0..n_rows-1 cut into consecutive groups of <= group_size (last may be smaller
    but is merged into the previous one if it would be tiny, so no group is a near-isolated handful of nodes)."""
    perm = np.random.default_rng(seed).permutation(n_rows)
    groups = [perm[i:i + group_size] for i in range(0, n_rows, group_size)]
    if len(groups) > 1 and len(groups[-1]) < group_size // 4:
        tail = groups.pop()                                   # pop FIRST, then merge into the new last group
        groups[-1] = np.concatenate([groups[-1], tail])
    return groups


def flow_host_edges(src: np.ndarray, dst: np.ndarray, k: int = 10, seed: int = 0) -> np.ndarray:
    """Undirected, de-duplicated edge_index (2, E) over LOCAL node ids 0..n-1. Rows with '' as endpoint (no IP)
    get no edge from that endpoint. Each node gets <= 2*ceil(k/2) edges per host it touches (src and dst)."""
    n = len(src); rng = np.random.default_rng(seed); half = (k + 1) // 2
    pairs = []
    hosts = np.concatenate([src, dst]); nodes = np.concatenate([np.arange(n), np.arange(n)])
    valid = hosts != ""
    hosts, nodes = hosts[valid], nodes[valid]
    order = np.argsort(hosts, kind="stable")
    hosts, nodes = hosts[order], nodes[order]
    cut = np.flatnonzero(hosts[1:] != hosts[:-1]) + 1
    for members in np.split(nodes, cut):
        members = np.unique(members)                 # a row with src == dst host counts once
        m = len(members)
        if m < 2:
            continue
        members = rng.permutation(members)
        for step in range(1, min(half, m - 1) + 1):  # link to the next `half` members in the cycle
            a = members; b = np.roll(members, -step)
            pairs.append(np.stack([a, b]))
    if not pairs:
        return np.zeros((2, 0), dtype=np.int64)
    e = np.concatenate(pairs, 1)
    e = np.concatenate([e, e[::-1]], 1)              # undirected
    e = e[:, e[0] != e[1]]
    e = np.unique(e, axis=1)                         # no duplicate edges
    return e.astype(np.int64)


def knn_edges(X: np.ndarray, k: int = 10) -> np.ndarray:
    """k nearest neighbours by Euclidean distance on the (scaled) features, symmetrised. O(n^2) per group, which is
    fine for groups of 512. Uses NO identity columns: X never contains them (assert_no_leakage upstream)."""
    n = len(X)
    if n < 2:
        return np.zeros((2, 0), dtype=np.int64)
    kk = min(k, n - 1)
    sq = (X * X).sum(1)
    d = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)  # squared distances
    np.fill_diagonal(d, np.inf)
    nb = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    src = np.repeat(np.arange(n), kk); dst = nb.ravel()
    e = np.stack([np.concatenate([src, dst]), np.concatenate([dst, src])])
    return np.unique(e, axis=1).astype(np.int64)


def build_graphs(X: np.ndarray, y: np.ndarray, src: np.ndarray | None = None, dst: np.ndarray | None = None,
                 kind: str = "flow_host", group_size: int = 512, k: int = 10, seed: int = 0, split: str = "train",
                 group_offset: int = 0) -> list:
    """Rows of ONE split (or one client's share of the train split) -> list[torch_geometric.data.Data] with
    x, y, edge_index, group_id, split, n_attack, and `row` (index into the given arrays, for bookkeeping).
    kind: flow_host | knn | none (no edges: the 'graph-free' control fed through the same GAT code)."""
    import torch
    from torch_geometric.data import Data
    graphs = []
    for gi, idx in enumerate(make_groups(len(y), group_size, seed)):
        if kind == "flow_host":
            e = flow_host_edges(src[idx], dst[idx], k, seed + gi)
        elif kind == "knn":
            e = knn_edges(X[idx], k)
        elif kind == "none":
            e = np.zeros((2, 0), dtype=np.int64)
        else:
            raise ValueError(kind)
        yy = y[idx]
        graphs.append(Data(x=torch.from_numpy(np.ascontiguousarray(X[idx], dtype=np.float32)),
                           y=torch.from_numpy(yy.astype(np.int64)), edge_index=torch.from_numpy(e),
                           row=torch.from_numpy(idx.astype(np.int64)), group_id=group_offset + gi, split=split,
                           n_attack=int((yy > 0).sum())))
    return graphs


def graph_stats(graphs) -> dict:
    """Sanity numbers for a built graph: size, degree, isolated nodes, label homophily (share of edges joining same-label
    nodes). High homophily on flow_host but not on knn is the identity-shortcut warning sign."""
    import torch
    n = sum(g.num_nodes for g in graphs); E = sum(g.edge_index.shape[1] for g in graphs)
    same, iso, maxdeg = 0, 0, 0
    for g in graphs:
        ei = g.edge_index
        if ei.numel():
            same += int((g.y[ei[0]] == g.y[ei[1]]).sum())
            deg = torch.bincount(ei[0], minlength=g.num_nodes)
            iso += int((deg == 0).sum()); maxdeg = max(maxdeg, int(deg.max()))
        else:
            iso += g.num_nodes
    return {"graphs": len(graphs), "nodes": n, "edges_directed": E, "mean_degree": round(E / max(n, 1), 2),
            "max_degree": maxdeg, "isolated_share": round(iso / max(n, 1), 4),
            "edge_homophily": round(same / max(E, 1), 4)}
