"""Small matplotlib helpers (headless). Every figure is regenerated from results/*.jsonl, never edited by hand."""
from __future__ import annotations

from pathlib import Path


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_val_curves(records: list[dict], path, title: str = "") -> None:
    """records: JSONL lines with a 'hist' list of {epoch|round, val_macro_f1}. One line per (model, graph, seed)."""
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4))
    for r in records:
        h = r.get("hist") or []
        if not h:
            continue
        xs = [e.get("epoch", e.get("round")) for e in h]
        ax.plot(xs, [e["val_macro_f1"] for e in h], lw=1.2, alpha=0.8,
                label=f"{r.get('model', r.get('name', '?'))}/{r.get('graph', '')} s{r.get('seed')}")
    ax.set_xlabel("epoch / round"); ax.set_ylabel("val macro-F1"); ax.set_title(title); ax.grid(alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)
