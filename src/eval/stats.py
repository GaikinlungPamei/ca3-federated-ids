"""Paired statistics over seeds vs a reference method."""
import numpy as np
from scipy import stats


def paired_compare(a, b, n_boot=10_000, seed=0):
    """a, b: metric per seed for method A and reference B on the SAME seeds (same order).
    Returns mean diff, wins, paired t-test, exact Wilcoxon, 95% t-CI and bootstrap CI of the mean diff,
    and Cohen's d_z (mean diff / std of diffs). Wilcoxon needs >= 6 seeds to be able to reach p < 0.05."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b; n = len(d)
    out = {"n": n, "mean_diff": float(d.mean()), "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    if n >= 2:
        sd = d.std(ddof=1)
        half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        out["ci95"] = [float(d.mean() - half), float(d.mean() + half)]
        rng = np.random.default_rng(seed)
        bm = d[rng.integers(0, n, (n_boot, n))].mean(1)
        out["ci95_boot"] = [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]
        if sd > 0:
            out["t"], out["p_t"] = map(float, stats.ttest_rel(a, b))
            out["d_z"] = float(d.mean() / sd)
    if n >= 2 and np.any(d != 0):
        out["p_wilcoxon"] = float(stats.wilcoxon(a, b, method="exact" if n <= 25 else "auto").pvalue)
    return out


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input). Controls family-wise error across the
    methods compared in one table."""
    p = np.asarray(pvals, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i]); adj[i] = min(1.0, running)
    return adj.tolist()
