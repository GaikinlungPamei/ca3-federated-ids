"""Smoke + determinism guard for the NumPy simulator (src/fl/simulate.py).
Synthetic data only, so it runs anywhere in seconds. Marked `smoke` (pytest -m smoke)."""
import numpy as np
import pytest

from src.fl.simulate import run

pytestmark = pytest.mark.smoke


def _toy(seed=0, n=4000, d=46, k=8):
    """Separable-ish toy data: class-dependent means, so a few SGD steps already beat chance."""
    rng = np.random.default_rng(seed)
    mu = rng.standard_normal((k, d)).astype(np.float32)
    def draw(m):
        y = rng.integers(0, k, m)
        return (mu[y] + rng.standard_normal((m, d))).astype(np.float32), y
    (Xtr, ytr), (Xva, yva), (Xte, yte) = draw(n), draw(800), draw(800)
    return dict(Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte)


@pytest.mark.parametrize("method,hp", [("fedavg_n", {}),
                                       ("ca3_robust", dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.5))])
def test_day1_simulator_runs_and_is_deterministic(method, hp):
    D = _toy()
    a = run(D, method, seed=3, rounds=2, n_clients=3, hp=hp)
    b = run(D, method, seed=3, rounds=2, n_clients=3, hp=hp)
    assert a["test"]["macro_f1"] == b["test"]["macro_f1"]          # same seed -> identical run
    assert a["test"]["acc"] > 1 / 8                                   # learned something
    w = np.array(a["hist"][-1]["weights"])
    assert np.isclose(w.sum(), 1.0) and np.all(w >= 0)
