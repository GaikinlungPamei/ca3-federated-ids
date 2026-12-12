"""Non-IID federated partition with UNEQUAL client sizes and skewed class mixes.
Per class c, client shares ~ Dirichlet(alpha * K * size_weights): small alpha = strong label skew;
size_weights (log-normal) make some clients big, some tiny, so Q_i (quality) and T_i (attack ratio)
genuinely differ across clients. Seeded => reproducible."""
import numpy as np


def dirichlet_partition(y, n_clients=10, alpha=0.5, size_sigma=1.0, min_size=300, seed=0):
    rng = np.random.default_rng(seed)
    for attempt in range(100):
        sw = rng.lognormal(0, size_sigma, n_clients); sw /= sw.sum()
        parts = [[] for _ in range(n_clients)]
        for c in np.unique(y):
            idx = rng.permutation(np.where(y == c)[0])
            p = rng.dirichlet(alpha * n_clients * sw)
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k] += chunk.tolist()
        if min(len(p) for p in parts) >= min_size:
            return [np.array(sorted(p)) for p in parts]
    raise RuntimeError("could not satisfy min_size; raise alpha or lower min_size")


# ---------------------------------------------------------------- graph data: partition by source host
def natural_partition(src, n_clients=10, seed=0):
    """Clients = groups of SOURCE HOSTS (Belarbi et al. 2023 give each ToN-IoT IP its own client). Hosts are
    assigned largest-first to the client with the fewest rows so far (seeded tie-break), so every host's traffic
    stays at one site and site sizes stay roughly balanced. Rows without a source host form their own pseudo-host.
    Returns a list of sorted row-index arrays, like dirichlet_partition."""
    src = np.asarray(src, dtype=object)
    hosts, inv, cnt = np.unique(src, return_inverse=True, return_counts=True)
    if len(hosts) < n_clients:
        raise ValueError(f"only {len(hosts)} source hosts for {n_clients} clients")
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(hosts)), -cnt))          # largest host first, seeded ties
    load = np.zeros(n_clients, dtype=np.int64); owner = np.empty(len(hosts), dtype=np.int64)
    for h in order:
        k = int(np.argmin(load)); owner[h] = k; load[k] += cnt[h]
    row_owner = owner[inv]
    return [np.flatnonzero(row_owner == k) for k in range(n_clients)]


def partition_stats(parts, y, n_classes):
    """Per-client size, attack count, attack ratio T and class counts (what the server would see as n_i, n_attack_i
    plus what only the experimenter sees: the class mix)."""
    out = []
    for k, p in enumerate(parts):
        c = np.bincount(y[p], minlength=n_classes)
        out.append({"client": k, "n": int(len(p)), "n_attack": int(c[1:].sum()), "T": round(float(c[1:].sum() / max(len(p), 1)), 4),
                    "classes_present": int((c > 0).sum()), "class_counts": c.tolist()})
    return out
