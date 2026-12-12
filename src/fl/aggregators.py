"""Aggregation rules. All take client weight vectors (K, P), global vector (P,), and metadata,
and return (new_global, weights_used)."""
import numpy as np


def softmax(x):
    e = np.exp(x - x.max()); return e / e.sum()


def cap_and_renorm(w, w_max, iters=50):
    """Clip weights at w_max and redistribute the excess to uncapped clients (stays a convex combination).
    Infeasible if w_max < 1/K (K weights cannot all be <= w_max and sum to 1): raise instead of silently
    exceeding the cap (cannot happen with K = 10 and w_max = 0.3)."""
    if w_max * len(w) < 1.0 - 1e-9:
        raise ValueError(f"w_max={w_max} < 1/K={1 / len(w):.3f}: cap infeasible")
    w = w.copy()
    for _ in range(iters):
        over = w > w_max
        if not over.any(): break
        excess = (w[over] - w_max).sum(); w[over] = w_max
        free = ~over
        if not free.any(): break
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def zscore(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def ca3_signals(n_i, attacks_i, W, w_global, delta_based=True):
    """T = attack ratio, Q = log-normalized size, V = 1 - cosine.
    delta_based=True (v2): cosine of each client's UPDATE (W_i - W_g) with the mean update.
    delta_based=False (original): cosine of raw weight vectors W_i and W_g."""
    T = attacks_i / n_i
    L = np.log1p(n_i); Q = L / L.max()
    if delta_based:
        D = W - w_global; ref = D.mean(0)
        cos = (D @ ref) / (np.linalg.norm(D, axis=1) * np.linalg.norm(ref) + 1e-12)
    else:
        cos = (W @ w_global) / (np.linalg.norm(W, axis=1) * np.linalg.norm(w_global) + 1e-12)
    return T, Q, 1.0 - cos


def robust_divergence(W, w_global):
    """V for CA3-robust. Reference = coordinate-wise MEDIAN update (a scaled/poisoned client cannot drag it,
    unlike the mean). V = direction term (1-cos to reference) + magnitude term |log(norm / median norm)|
    (cosine alone is blind to scaled updates). Returns a ONE-SIDED robust z-score: only clients that are
    unusually divergent vs. the median client are penalised; honest clients are left alone."""
    D = W - w_global; ref = np.median(D, axis=0)
    nrm = np.linalg.norm(D, axis=1) + 1e-12
    cos = (D @ ref) / (nrm * (np.linalg.norm(ref) + 1e-12))
    V = (1.0 - cos) + np.abs(np.log(nrm / np.median(nrm)))
    mad = 1.4826 * np.median(np.abs(V - np.median(V))) + 1e-6
    return np.clip((V - np.median(V)) / mad, 0.0, 10.0)


def clip_to_median_norm(D):
    """Norm-bound every update Delta_i to the median client norm (bounded influence; CA3-v4)."""
    nrm = np.linalg.norm(D, axis=1); M = np.median(nrm)
    return D * np.minimum(1.0, M / np.maximum(nrm, 1e-12))[:, None]


def size_slope(n_i: np.ndarray, norms: np.ndarray) -> float:
    """CA3-v5: slope b of log(update length) on log(reported size), by Siegel's repeated median (tolerates up to half
    of the sites being arbitrary). Honest sites with more data take more local steps, so their updates are longer
    (measured slope ~0.4-0.5 on ToN-IoT). Clipped to [0, 1]: more data should not shorten an update, and with bounded
    step size the displacement after s steps is at most proportional to s. No two different sizes -> 0 (v4 reference)."""
    x = np.log(np.maximum(np.asarray(n_i, float), 1.0))
    y = np.log(np.maximum(np.asarray(norms, float), 1e-12))
    dx = x[None, :] - x[:, None]; dy = y[None, :] - y[:, None]
    ok = np.abs(dx) > 1e-9                                   # pairs with equal sizes carry no slope information
    per = [np.median(dy[i, ok[i]] / dx[i, ok[i]]) for i in range(len(x)) if ok[i].any()]
    return float(np.clip(np.median(per), 0.0, 1.0)) if per else 0.0


def size_consistent_divergence(W: np.ndarray, w_global: np.ndarray, n_i: np.ndarray) -> np.ndarray:
    """V for CA3-v5: as robust_divergence (v4), but the length term compares each update with the length EXPECTED for
    the size the site reported, c * n_i^b (b from size_slope, c = median of length / n^b), instead of the median
    length. Large or small honest sites are no longer penalised for their size; a scaled update, or a site whose
    reported size does not match its update, still stands out. With b = 0 this is exactly v4's divergence."""
    D = W - w_global; ref = np.median(D, axis=0)
    nrm = np.linalg.norm(D, axis=1) + 1e-12
    cos = (D @ ref) / (nrm * (np.linalg.norm(ref) + 1e-12))
    nn = np.maximum(np.asarray(n_i, float), 1.0)
    b = size_slope(nn, nrm)
    if b == 0.0:
        expected = np.median(nrm)                            # same arithmetic as v4 -> identical result
    else:
        scale = nn ** b; expected = np.median(nrm / scale) * scale
    V = (1.0 - cos) + np.abs(np.log(nrm / expected))
    mad = 1.4826 * np.median(np.abs(V - np.median(V))) + 1e-6
    return np.clip((V - np.median(V)) / mad, 0.0, 10.0)


def ca3_v5_weights(W, w_global, n_i, attacks_i, hp):
    """CA3-v5 client weights: the CA3-v4 formula with size_consistent_divergence in place of robust_divergence.
    T uses max(n, 1) so a reported size of 0 cannot produce inf/NaN (identical to v4 for n >= 1)."""
    T = attacks_i / np.maximum(n_i, 1.0); Q = np.log1p(n_i) / np.log1p(n_i).max()
    infl = hp["alpha"] * zscore(T) + hp["beta"] * zscore(Q) - hp["gamma"] * size_consistent_divergence(W, w_global, n_i)
    return cap_and_renorm(softmax(infl / hp["tau"]), hp.get("w_max", 0.3))


def running_score(z: np.ndarray, z_prev, rho: float) -> np.ndarray:
    """CA3-v6 memory: rho * this round's score + (1 - rho) * last round's running score. z_prev = None (round 1) gives z;
    rho = 1 forgets everything, which is CA3-v5. A score that alternates every round keeps rho / (2 - rho) of its swing."""
    if not 0.0 < rho <= 1.0:
        raise ValueError(f"memory rho={rho} must be in (0, 1]")
    return z if z_prev is None else rho * z + (1.0 - rho) * np.asarray(z_prev, float)


def ca3_v6_scores(W: np.ndarray, w_global: np.ndarray, n_i: np.ndarray, hp: dict) -> np.ndarray:
    """This round's running divergence score per site. Pure: the memory itself (hp["z_prev"]: last round's value, None in
    round 1) is kept by the round loop. The key is required, so a caller without memory fails instead of running v5."""
    return running_score(size_consistent_divergence(W, w_global, n_i), hp["z_prev"], hp["mem_rho"])


def ca3_v6_weights(W, w_global, n_i, attacks_i, hp):
    """CA3-v6 client weights: the CA3-v5 formula with the running score in place of the one-round score. Why: on the
    natural split v5's one-round penalty pushes the largest site down one round and lets it back the next."""
    T = attacks_i / np.maximum(n_i, 1.0); Q = np.log1p(n_i) / np.log1p(n_i).max()
    infl = hp["alpha"] * zscore(T) + hp["beta"] * zscore(Q) - hp["gamma"] * ca3_v6_scores(W, w_global, n_i, hp)
    return cap_and_renorm(softmax(infl / hp["tau"]), hp.get("w_max", 0.3))


def ca3_robust_weights(W, w_global, n_i, attacks_i, hp):
    """The CA3-robust client weights (identical formula to the 'ca3_robust' branch, factored out for v4/ctx)."""
    T = attacks_i / n_i; Q = np.log1p(n_i) / np.log1p(n_i).max()
    infl = hp["alpha"] * zscore(T) + hp["beta"] * zscore(Q) - hp["gamma"] * robust_divergence(W, w_global)
    return cap_and_renorm(softmax(infl / hp["tau"]), hp.get("w_max", 0.3))


def class_context_head(new, D, w, ctx, hp):
    """Class-context head aggregation (CA3-ctx, an early candidate). Row c of the classifier head (its H
    weights + bias) is aggregated with v_ic proportional to w_i * (count_ic + s)^rho, renormalised per class and capped
    at w_max: clients that actually hold class c steer the row that scores class c. rho = 0 gives back the body
    weights (ablation). Counts are client-reported (gameable; bounded by the per-class cap and by w_i)."""
    cnt = np.asarray(ctx["class_counts"], float)                 # (K, C) reported per-class counts
    ow, C, H = ctx["head_w"]; ob = ctx["head_b"][0]
    rho, s = hp.get("rho", 1.0), hp.get("smooth", 1.0)
    V = w[:, None] * (cnt + s) ** rho                             # (K, C)
    V = V / V.sum(0, keepdims=True)
    wmax = hp.get("w_max_head", hp.get("w_max", 0.3))
    if wmax * len(w) >= 1.0:
        V = np.stack([cap_and_renorm(V[:, c], wmax) for c in range(C)], 1)
    Dh = D[:, ow:ow + C * H].reshape(len(w), C, H)
    new[ow:ow + C * H] = new[ow:ow + C * H] - (w[:, None, None] * Dh).sum(0).ravel() + np.einsum("kc,kch->ch", V, Dh).ravel()
    new[ob:ob + C] = new[ob:ob + C] - (w[:, None] * D[:, ob:ob + C]).sum(0) + (V * D[:, ob:ob + C]).sum(0)
    return new


def aggregate(method, W, w_global, n_i, attacks_i, hp):
    K = len(W)
    if method == "fedavg_n":              # TRUE FedAvg: weight by sample count
        w = n_i / n_i.sum()
    elif method == "fedavg_equal":        # 1/K, what your project files call "FedAvg"
        w = np.full(K, 1.0 / K)
    elif method == "ca3_original":        # exactly as written in the design docs
        T, Q, V = ca3_signals(n_i, attacks_i, W, w_global, delta_based=False)
        w = softmax(hp["alpha"] * T + hp["beta"] * Q - hp["gamma"] * V)
    elif method == "ca3_v2":              # + z-score signals, temperature tau, delta-based V, weight cap
        T, Q, V = ca3_signals(n_i, attacks_i, W, w_global, delta_based=hp.get("delta_v", True))
        infl = hp["alpha"] * zscore(T) + hp["beta"] * zscore(Q) - hp["gamma"] * zscore(V)
        w = cap_and_renorm(softmax(infl / hp["tau"]), hp.get("w_max", 1.0))
    elif method == "ca3_robust":          # v3: robust one-sided divergence penalty, z-scored T and Q
        T = attacks_i / n_i; Q = np.log1p(n_i) / np.log1p(n_i).max()
        infl = hp["alpha"] * zscore(T) + hp["beta"] * zscore(Q) - hp["gamma"] * robust_divergence(W, w_global)
        w = cap_and_renorm(softmax(infl / hp["tau"]), hp.get("w_max", 0.3))
    elif method in ("ca3_v4", "ca3_ctx"):  # early CA3 candidates: robust weights on norm-bounded updates
        w = ca3_robust_weights(W, w_global, n_i, attacks_i, hp)
        D = clip_to_median_norm(W - w_global)
        new = w_global.astype(np.float64) + (w[:, None] * D).sum(0)
        if method == "ca3_ctx":
            new = class_context_head(new, D, w, hp["ctx"], hp)   # hp["ctx"]: reported class counts + head layout
        return new.astype(np.float32), w
    elif method in ("ca3_v5", "ca3_v6"):  # Phase II: v4 with the size-consistent length reference; v6 = v5 whose
        wfun = ca3_v5_weights if method == "ca3_v5" else ca3_v6_weights   # divergence score has a memory
        w = wfun(W, w_global, n_i, attacks_i, hp)
        D = clip_to_median_norm(W - w_global)
        new = w_global.astype(np.float64) + (w[:, None] * D).sum(0)
        return new.astype(np.float32), w
    elif method == "normclip":            # FedAvg on norm-bounded updates (Sun et al. 2019; Entente's NB)
        D = W - w_global; nrm = np.linalg.norm(D, axis=1)
        M = hp.get("clip_norm") or float(np.median(nrm))           # data-driven bound: the median client norm
        D = D * np.minimum(1.0, M / np.maximum(nrm, 1e-12))[:, None]
        w = n_i / n_i.sum()
        return (w_global + (w[:, None] * D).sum(0)).astype(np.float32), w
    elif method == "multikrum":           # Blanchard et al. 2017; average of the m most "central" updates
        f = int(hp.get("f", round(0.2 * K))); m = int(hp.get("m", K - f))
        nb = max(1, K - f - 2)                                     # neighbours counted in each Krum score
        d2 = ((W[:, None, :] - W[None, :, :]) ** 2).sum(-1)       # (K, K) squared distances (K is small)
        np.fill_diagonal(d2, np.inf)
        score = np.sort(d2, axis=1)[:, :nb].sum(1)
        sel = np.argsort(score, kind="stable")[:m]
        w = np.zeros(K); w[sel] = 1.0 / m
    elif method == "median":              # robust baseline: coordinate-wise median
        return np.median(W, axis=0).astype(np.float32), np.full(K, 1.0 / K)
    elif method == "trimmed":             # robust baseline: coordinate-wise trimmed mean (drop 20% each side)
        k = max(1, int(0.2 * K)); S = np.sort(W, axis=0)
        return S[k:K - k].mean(0).astype(np.float32), np.full(K, 1.0 / K)
    else:
        raise ValueError(method)
    return (w[:, None] * W).sum(0).astype(np.float32), w
