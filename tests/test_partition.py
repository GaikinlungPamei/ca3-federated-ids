import numpy as np

from src.data.partition import dirichlet_partition

Y = np.random.default_rng(0).integers(0, 8, 20_000)


def test_same_seed_same_partition():
    a = dirichlet_partition(Y, 10, 0.5, seed=3); b = dirichlet_partition(Y, 10, 0.5, seed=3)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))


def test_every_index_used_exactly_once_and_min_size():
    parts = dirichlet_partition(Y, 10, 0.5, seed=1)
    allidx = np.concatenate(parts)
    assert len(allidx) == len(Y) and len(np.unique(allidx)) == len(Y)
    assert min(len(p) for p in parts) >= 300
