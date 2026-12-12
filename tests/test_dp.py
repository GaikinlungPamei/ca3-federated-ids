"""Guards for src/privacy/dp_updates.py (DP options A and B)."""
import numpy as np
import pytest

pytest.importorskip("dp_accounting")
from src.privacy.dp_updates import central_dp_mean, clip_update, epsilon, noise_for_epsilon  # noqa: E402


def test_clip_update_bounds_norm_and_keeps_small_updates():
    v = np.array([3.0, 4.0])
    assert np.isclose(np.linalg.norm(clip_update(v, 1.0)), 1.0)
    assert np.allclose(clip_update(v, 10.0), v)


def test_epsilon_reference_values_and_monotonic():
    e = epsilon(2.85, 20)                                       # feasibility example (eps ~ 8)
    assert 7.5 < e < 8.1
    assert epsilon(5.0, 20) < e < epsilon(2.0, 20)
    assert epsilon(1.0, 100, sample_rate=0.01) < epsilon(1.0, 100)   # subsampling amplifies privacy
    z = noise_for_epsilon(4.0, 20); assert abs(epsilon(z, 20) - 4.0) < 0.05


def test_central_dp_mean_noise_scale():
    rng = np.random.default_rng(0); K, P = 10, 20000
    W = np.zeros((K, P), np.float32); g = np.zeros(P, np.float32)
    new, w = central_dp_mean(W, g, clip=1.0, z=2.0, rng=rng)
    assert np.allclose(w, 0.1) and abs(new.std() - 2.0 / K) < 0.01    # noise std = z C / K


