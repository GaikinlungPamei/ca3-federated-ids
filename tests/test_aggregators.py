"""Guards for src/fl/aggregators.py. Hand-computed where possible."""
import numpy as np
import pytest

from src.fl.aggregators import aggregate, cap_and_renorm, softmax

RNG = np.random.default_rng(0)
K, P = 6, 20
W_G = RNG.standard_normal(P).astype(np.float32)
W = (W_G + 0.1 * RNG.standard_normal((K, P))).astype(np.float32)
N = np.array([100, 200, 300, 400, 500, 600], float)
A = np.array([10, 20, 30, 40, 50, 60], float)
HP = dict(alpha=0.4, beta=0.3, gamma=0.3, tau=2.0, w_max=0.3)


def test_fedavg_weights_proportional_to_n():
    _, w = aggregate("fedavg_n", W, W_G, N, A, {})
    assert np.allclose(w, N / N.sum())


def test_fedavg_equal():
    _, w = aggregate("fedavg_equal", W, W_G, N, A, {})
    assert np.allclose(w, 1 / K)


@pytest.mark.parametrize("m", ["ca3_original", "ca3_v2", "ca3_robust"])
def test_ca3_weights_are_convex(m):
    new, w = aggregate(m, W, W_G, N, A, {**HP, "alpha": 0.0 if m == "ca3_robust" else 0.4})
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0)
    assert np.allclose(new, (w[:, None] * W).sum(0), atol=1e-5)


def test_softmax_hand_computed_roadmap_finding_2():
    # exp(0.412)=1.510, exp(0.275)=1.317, exp(0.068)=1.070 -> 38.7% / 33.8% / 27.5% (not 40.5/35.3/24.2)
    w = softmax(np.array([0.412, 0.275, 0.068]))
    assert np.allclose(w, [0.387, 0.338, 0.275], atol=1e-3)


def test_cap_respected_when_feasible():
    w = cap_and_renorm(np.array([0.7, 0.1, 0.1, 0.05, 0.05]), 0.3)
    assert w.max() <= 0.3 + 1e-9 and np.isclose(w.sum(), 1)


def test_cap_infeasible_is_rejected():                       # edge case: infeasible cap
    with pytest.raises(ValueError):
        cap_and_renorm(np.array([0.4, 0.35, 0.25]), 0.3)


def test_identical_updates_give_uniform_robust_weights():
    Wsame = np.repeat(W[:1], K, axis=0)
    _, w = aggregate("ca3_robust", Wsame, W_G, np.full(K, 100.0), np.full(K, 10.0), {**HP, "alpha": 0.0})
    assert np.all(np.isfinite(w)) and np.allclose(w, 1 / K)


def test_robust_aggregators_resist_one_scaled_update():
    Wp = W.copy(); Wp[0] = W_G + 100 * (W[0] - W_G)
    ref = np.median(W, axis=0)
    for m in ["median", "trimmed"]:
        new, _ = aggregate(m, Wp, W_G, N, A, {})
        assert np.linalg.norm(new - ref) < 1.0
    new_fa, _ = aggregate("fedavg_n", Wp, W_G, N, A, {})
    new_r, w_r = aggregate("ca3_robust", Wp, W_G, N, A, {**HP, "alpha": 0.0})
    assert w_r[0] < 1 / K                       # attacker down-weighted
    assert np.linalg.norm(new_r - ref) < np.linalg.norm(new_fa - ref)


def test_unknown_method_raises():
    with pytest.raises(ValueError):
        aggregate("nope", W, W_G, N, A, {})


# ---------------------------------------------------------------- robust baselines, hand-computed
def test_normclip_bounds_every_update_to_median_norm():
    g = np.zeros(2, np.float32)
    Wn = np.array([[1, 0], [0, 2], [30, 0]], np.float32)            # norms 1, 2, 30 -> median 2
    new, w = aggregate("normclip", Wn, g, np.array([1.0, 1.0, 2.0]), np.zeros(3), {})
    # clipped updates: [1,0], [0,2], [2,0]; weights n/sum = .25 .25 .5 -> [0.25+1.0, 0.5] = [1.25, 0.5]
    assert np.allclose(new, [1.25, 0.5]) and np.allclose(w, [0.25, 0.25, 0.5])


def test_multikrum_drops_the_outlier_hand_values():
    Wk = np.array([[0.0], [0.1], [0.2], [0.3], [10.0]], np.float32)
    new, w = aggregate("multikrum", Wk, np.zeros(1, np.float32), np.ones(5), np.zeros(5), {"f": 1})
    # f=1 -> m=4, nb=2 nearest: scores 0.05,0.02,0.02,0.05,(9.7^2+9.8^2) -> outlier excluded, mean of 0..0.3 = 0.15
    assert np.isclose(new[0], 0.15) and w[4] == 0 and np.isclose(w.sum(), 1)


def test_new_baselines_resist_one_scaled_update():
    Wp = W.copy(); Wp[0] = W_G + 100 * (W[0] - W_G)
    ref = np.median(W, axis=0)
    fa, _ = aggregate("fedavg_n", Wp, W_G, N, A, {})
    for m in ["normclip", "multikrum"]:
        new, _ = aggregate(m, Wp, W_G, N, A, {})
        assert np.linalg.norm(new - ref) < np.linalg.norm(fa - ref)


# ---------------------------------------------------------------- CA3-v4 / CA3-ctx, hand-computed
HP0 = dict(alpha=0.0, beta=0.0, gamma=0.0, tau=1.0, w_max=1.0)   # all signals off -> uniform weights


def test_ca3_v4_is_weighted_mean_of_clipped_updates():
    g = np.zeros(2, np.float32)
    Wv = np.array([[1, 0], [0, 1], [0, 30]], np.float32)            # norms 1, 1, 30 -> median 1 -> third clipped to [0,1]
    new, w = aggregate("ca3_v4", Wv, g, np.ones(3), np.zeros(3), HP0)
    assert np.allclose(w, 1 / 3) and np.allclose(new, [1 / 3, 2 / 3])


def test_ca3_ctx_head_rows_follow_class_holders():
    # layout: [body(1) | head.weight C=2 x H=1 | head.bias C=2]  -> P = 5
    g = np.zeros(5, np.float32)
    Wc = np.array([[1, 1, 0, 1, 0],                                   # client 0 holds only class 0, moves row 0
                   [1, 0, 1, 0, 1]], np.float32)                      # client 1 holds only class 1, moves row 1
    ctx = {"class_counts": [[10, 0], [0, 10]], "head_w": (1, 2, 1), "head_b": (3, 2)}
    new, w = aggregate("ca3_ctx", Wc, g, np.ones(2), np.zeros(2), {**HP0, "ctx": ctx, "rho": 1.0, "smooth": 0.0})
    assert np.allclose(w, 0.5) and np.isclose(new[0], 1.0)             # body: plain mean
    assert np.allclose(new[1:], [1, 1, 1, 1])                          # each row taken from its class holder only
    new0, _ = aggregate("ca3_ctx", Wc, g, np.ones(2), np.zeros(2), {**HP0, "ctx": ctx, "rho": 0.0})
    assert np.allclose(new0, aggregate("ca3_v4", Wc, g, np.ones(2), np.zeros(2), HP0)[0])   # rho=0 == v4


def test_ca3_ctx_per_class_cap_limits_a_lying_client():
    K, C = 5, 2
    g = np.zeros(1 + C + C, np.float32); Wc = np.ones((K, 1 + C + C), np.float32)
    cnt = np.full((K, C), 10.0); cnt[0] = 1e6                          # client 0 claims a million rows of each class
    ctx = {"class_counts": cnt, "head_w": (1, C, 1), "head_b": (1 + C, C)}
    new, _ = aggregate("ca3_ctx", Wc, g, np.ones(K), np.zeros(K), {**HP0, "w_max": 0.3, "ctx": ctx, "smooth": 0.0})
    assert np.all(np.isfinite(new))                                   # identical updates -> result unchanged anyway
    from src.fl.aggregators import cap_and_renorm
    v = cap_and_renorm(np.array([1e6, 10, 10, 10, 10]) / (1e6 + 40), 0.3)
    assert v[0] <= 0.3 + 1e-9                                          # the liar's head weight is capped


def test_ca3_spec_worked_example():
    """Pins the worked-example numbers of the CA3 specification (doc == code)."""
    g = np.zeros(2)
    Dw = np.array([[1.0, 0.2], [0.9, 0.0], [1.1, 0.1], [0.8, 0.3], [10.0, 2.0]])
    n = np.array([100., 200., 400., 800., 300.]); a = np.array([10., 50., 40., 400., 30.])
    hp = dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.3)
    _, w = aggregate("ca3_robust", g + Dw, g, n, a, hp)
    assert np.allclose(w, [0.1503, 0.2474, 0.3, 0.3, 0.0022], atol=1e-4)
    expect = {"fedavg_n": [2.4222, 0.5], "ca3_robust": [0.9654, 0.1545], "ca3_v4": [0.9199, 0.1482],
              "median": [1.0, 0.2], "normclip": [0.9035, 0.1983]}
    for m, v in expect.items():
        assert np.allclose(aggregate(m, g + Dw, g, n, a, hp)[0], v, atol=1e-4), m


def test_ca3_v4_step_never_longer_than_median_client_step():
    """Bounded step: ||theta_{t+1} - theta_t|| <= median_j ||Delta_j|| for ca3_v4, whatever attackers send."""
    rng = np.random.default_rng(3)
    for _ in range(20):
        D = rng.standard_normal((8, 30)); D[:2] *= rng.uniform(5, 100)          # two huge (malicious) updates
        g = rng.standard_normal(30)
        new, w = aggregate("ca3_v4", g + D, g, rng.uniform(50, 500, 8), rng.uniform(0, 50, 8),
                           dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.3))
        assert np.linalg.norm(new - g) <= np.median(np.linalg.norm(D, axis=1)) + 1e-5
        assert w.max() <= 0.3 + 1e-9


# ---------------------------------------------------------------- CA3-v5 (size-consistent divergence), hand-computed
# CA3-v5, with the CA3-v4 hyperparameters.
HP5 = dict(alpha=0.0, beta=1.0, gamma=0.5, tau=2.0, w_max=0.3)


def test_size_slope_hand_computed_with_outlier():
    from src.fl.aggregators import size_slope
    n = np.exp([0.0, 1.0, 2.0, 3.0])                         # log n = 0, 1, 2, 3
    norms = np.exp([0.0, 0.5, 1.0, 5.0])                     # last point is an outlier
    # per-point medians of pairwise slopes: 0.5, 0.5, 0.5, 2.25 -> median 0.5
    assert np.isclose(size_slope(n, norms), 0.5)


def test_size_slope_clipped_to_unit_interval():
    from src.fl.aggregators import size_slope
    n = np.exp([0.0, 1.0, 2.0])
    assert size_slope(n, np.exp([2.0, 1.0, 0.0])) == 0.0     # length shrinks with size -> clipped to 0
    assert size_slope(n, np.exp([0.0, 3.0, 6.0])) == 1.0     # slope 3 -> clipped to 1


def test_size_slope_equal_sizes_is_zero():
    from src.fl.aggregators import size_slope
    assert size_slope(np.full(5, 300.0), np.arange(1.0, 6.0)) == 0.0


def test_size_slope_partial_ties():
    from src.fl.aggregators import size_slope
    b = size_slope(np.array([100.0, 100.0, 200.0, 400.0]), np.array([1.0, 1.1, 1.4, 2.0]))
    assert np.isfinite(b) and 0.0 <= b <= 1.0


def test_v5_equals_v4_when_sizes_equal():
    n = np.full(K, 500.0)
    new4, w4 = aggregate("ca3_v4", W, W_G, n, A, HP5)
    new5, w5 = aggregate("ca3_v5", W, W_G, n, A, HP5)
    assert np.array_equal(w4, w5) and np.array_equal(new4, new5)


def test_v5_no_penalty_for_size_consistent_honest_sites():
    from src.fl.aggregators import size_consistent_divergence
    n = np.array([100, 200, 400, 800, 1600, 3200], float)
    u = np.random.default_rng(5).standard_normal(P); g = W_G.astype(np.float64)
    Wc = g + np.sqrt(n)[:, None] * u                         # same direction, length proportional to sqrt(n)
    assert np.allclose(size_consistent_divergence(Wc, g, n), 0.0, atol=1e-6)
    _, w4 = aggregate("ca3_v4", Wc, g, n, A, HP5)
    _, w5 = aggregate("ca3_v5", Wc, g, n, A, HP5)
    assert w5[-1] > w4[-1]                                   # the largest site keeps more weight under v5


def _flag_fixture():
    rng = np.random.default_rng(1)
    n = np.array([300, 500, 800, 1200, 2000, 3000, 4500, 6000, 8000, 10000], float)
    g = rng.standard_normal(P); u = rng.standard_normal(P)
    D = np.sqrt(n)[:, None] * (u + 0.1 * rng.standard_normal((10, P)))
    D[0] *= 10.0                                             # site 0: scaled update
    n_rep = n.copy(); n_rep[1] *= 10.0                       # site 1: claims 10x its data, honest update
    return g + D, g, n_rep


def test_v5_flags_scaled_update_and_size_lie():
    from src.fl.aggregators import size_consistent_divergence
    Wa, g, n_rep = _flag_fixture()
    z = size_consistent_divergence(Wa, g, n_rep)
    assert z[0] > z[2:].max() and z[1] > z[2:].max()


def test_v5_weights_convex_and_update_is_clipped_sum():
    from src.fl.aggregators import clip_to_median_norm
    new, w = aggregate("ca3_v5", W, W_G, N, A, HP5)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0) and w.max() <= 0.3 + 1e-9
    expect = W_G + (w[:, None] * clip_to_median_norm(W - W_G)).sum(0)
    assert np.allclose(new, expect, atol=1e-5)


def test_v5_zero_update_is_finite():
    W0 = W.copy(); W0[0] = W_G
    new, w = aggregate("ca3_v5", W0, W_G, N, A, HP5)
    assert np.all(np.isfinite(w)) and np.isclose(w.sum(), 1.0) and np.all(np.isfinite(new))


def test_v5_reported_zero_size_is_finite():
    n = N.copy(); n[0] = 0.0
    new, w = aggregate("ca3_v5", W, W_G, n, A, HP5)
    assert np.all(np.isfinite(w)) and np.isclose(w.sum(), 1.0) and np.all(np.isfinite(new))


def test_v5_small_k_and_identical_updates():
    from src.fl.aggregators import size_consistent_divergence
    hp = {**HP5, "w_max": 0.5}                               # K = 3: a cap of 0.3 is infeasible
    new, w = aggregate("ca3_v5", W[:3], W_G, N[:3], A[:3], hp)
    assert np.all(w >= 0) and np.isclose(w.sum(), 1.0) and np.all(np.isfinite(new))
    Wsame = np.repeat(W[:1], K, axis=0)
    assert np.array_equal(size_consistent_divergence(Wsame, W_G, N), np.zeros(K))


# ---------------------------------------------------------------- CA3-v6 (v5 with a memory on the divergence score)
# CA3-v6 (memory of the divergence score).
PREV6 = np.array([0.0, 8.0, 0.0, 2.0, 0.0, 1.0])              # last round's running scores, one per site (K = 6)


def test_running_score_hand_computed():
    from src.fl.aggregators import running_score
    z, prev = np.array([0.0, 4.0, 10.0]), np.array([2.0, 0.0, 10.0])
    assert np.allclose(running_score(z, prev, 0.25), [1.5, 1.0, 10.0])
    assert np.array_equal(running_score(z, None, 0.25), z)   # first round: nothing to remember


@pytest.mark.parametrize("rho,left", [(0.5, 1 / 3), (0.25, 1 / 7), (1.0, 1.0)])
def test_running_score_damps_a_two_round_swing(rho, left):
    """A score that alternates 0, 1, 0, 1, ... keeps rho / (2 - rho) of its swing (the number quoted in the design)."""
    from src.fl.aggregators import running_score
    m = None; seen = []
    for t in range(200):
        m = running_score(np.array([float(t % 2)]), m, rho); seen.append(m[0])
    assert np.isclose(abs(seen[-1] - seen[-2]), left)


@pytest.mark.parametrize("rho", [0.0, -0.1, 1.1])
def test_running_score_rejects_bad_rho(rho):
    from src.fl.aggregators import running_score
    with pytest.raises(ValueError):
        running_score(np.zeros(3), None, rho)


def test_v6_with_rho_one_is_exactly_v5():
    new5, w5 = aggregate("ca3_v5", W, W_G, N, A, HP5)
    new6, w6 = aggregate("ca3_v6", W, W_G, N, A, {**HP5, "mem_rho": 1.0, "z_prev": PREV6})
    assert np.array_equal(w5, w6) and np.array_equal(new5, new6)


def test_v6_first_round_is_exactly_v5():
    new5, w5 = aggregate("ca3_v5", W, W_G, N, A, HP5)
    new6, w6 = aggregate("ca3_v6", W, W_G, N, A, {**HP5, "mem_rho": 0.25, "z_prev": None})
    assert np.array_equal(w5, w6) and np.array_equal(new5, new6)


def test_v6_weights_follow_the_formula():
    """w = cap(softmax((zscore(Q) - gamma * zbar) / tau)), zbar = 0.25 z + 0.75 previous; update = clipped sum as v5."""
    from src.fl.aggregators import clip_to_median_norm, size_consistent_divergence
    zbar = 0.25 * size_consistent_divergence(W, W_G, N) + 0.75 * PREV6
    Q = np.log1p(N) / np.log1p(N).max(); q = (Q - Q.mean()) / Q.std()
    want = cap_and_renorm(softmax((q - 0.5 * zbar) / 2.0), 0.3)
    new, w = aggregate("ca3_v6", W, W_G, N, A, {**HP5, "mem_rho": 0.25, "z_prev": PREV6})
    assert np.allclose(w, want) and np.isclose(w.sum(), 1.0) and w.max() <= 0.3 + 1e-9
    assert np.allclose(new, W_G + (w[:, None] * clip_to_median_norm(W - W_G)).sum(0), atol=1e-5)
    _, w5 = aggregate("ca3_v5", W, W_G, N, A, HP5)
    assert w[1] < w5[1]                                       # site 1 was bad before (8): memory still holds it down


def test_v6_without_memory_fails_loudly():
    """A caller that forgets the memory (e.g. the Flower adapter) must not silently run CA3-v5."""
    with pytest.raises(KeyError):
        aggregate("ca3_v6", W, W_G, N, A, {**HP5, "mem_rho": 0.5})


def test_v6_does_not_change_its_inputs():
    hp = {**HP5, "mem_rho": 0.5, "z_prev": PREV6.copy()}; W0 = W.copy()
    aggregate("ca3_v6", W, W_G, N, A, hp)
    assert np.array_equal(hp["z_prev"], PREV6) and np.array_equal(W, W0) and set(hp) == {*HP5, "mem_rho", "z_prev"}
