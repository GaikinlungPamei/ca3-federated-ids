"""Guards for src/fl/attacks.py: attackers depend only on the seed; attacks do what the threat model says."""
import numpy as np

from src.fl.attacks import apply_update_attack, pick_malicious, reported_metadata


def test_pick_malicious_seed_only_and_fraction():
    assert pick_malicious(10, 0.2, seed=3) == pick_malicious(10, 0.2, seed=3)
    assert len(pick_malicious(10, 0.2, 0)) == 2 and len(pick_malicious(20, 0.2, 0)) == 4
    assert pick_malicious(10, 0.0, 0) == []


def test_update_attacks_hand_values():
    g = np.zeros(4, np.float32); c = np.array([1, 0, -1, 2], np.float32)
    assert np.allclose(apply_update_attack("scale", g, c, 10), 10 * c)
    assert np.allclose(apply_update_attack("sign_flip", g, c, 1), -c)
    n = apply_update_attack("noise", g, c, 1.0, np.random.default_rng(0))
    assert n.shape == c.shape and not np.allclose(n, c)


def test_metadata_lies():
    assert reported_metadata(None, 100, 30) == (100.0, 30.0)
    assert reported_metadata("lie_T", 100, 30) == (100.0, 99.0)
    assert reported_metadata("lie_n", 100, 30) == (1000.0, 300.0)


def test_adaptive_attack_hand_values():
    """Phase II: size-consistent liar. Reports 10x its data; sends a sign-flipped update stretched by sqrt(10),
    the length the square-root size law predicts for 10x data. attack_factor does not change it."""
    from src.fl.attacks import reported_class_counts
    g = np.zeros(4, np.float32); c = np.array([1, 0, -1, 2], np.float32)
    assert np.allclose(apply_update_attack("adaptive", g, c, 10.0), -np.sqrt(10.0) * c)
    assert np.allclose(apply_update_attack("adaptive", g, c, 3.0), -np.sqrt(10.0) * c)
    assert reported_metadata("adaptive", 100, 30) == (1000.0, 300.0)
    assert np.allclose(reported_class_counts("adaptive", np.array([5, 0, 2])), [50, 0, 20])
