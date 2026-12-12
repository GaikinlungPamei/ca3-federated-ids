"""Figures for the journal paper, drawn only from results/ (logged run fields; nothing typed in). See analysis.py.

  python make_figures.py [clean] [attack] [mechanism] [rounds]     (no argument: all four) -> figures/fig_<name>.pdf + .png

clean      paired macro-F1 difference to FedAvg with 95% CI, seven rules, five clean settings; one x axis per dataset
attack     mean macro-F1 (seeds 400-405) of the eight rules, without attack and under the five attacks, two datasets
mechanism  (a) update length against reported size in ONE round fixed by rule (first seed, round R/2 of the natural split);
           (b) weight of the largest site per round, mean over the ten seeds, with its FedAvg share
rounds     post hoc: validation macro-F1 per round on the natural split, mean over ten seeds, four rules
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

import analysis as A  # noqa: E402
from src.fl.aggregators import size_slope  # noqa: E402  (path set by analysis)

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GREY, GRID = "#191919", "#666666", "#8c8c8c", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq", ["#f4f8fe", "#bcd8f7", "#6aa9ea", "#257de0", "#0f4f9e"])
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "axes.unicode_minus": True})
TITLE = {"T01": r"TON_IoT, $\alpha=0.1$", "T05": r"TON_IoT, $\alpha=0.5$", "TN": "TON_IoT, natural",
         "E01": r"Edge-IIoTset, $\alpha=0.1$", "E05": r"Edge-IIoTset, $\alpha=0.5$"}


def save(fig, name):
    p = A.HERE / "figures" / f"fig_{name}.pdf"
    p.parent.mkdir(exist_ok=True)
    fig.savefig(p, bbox_inches="tight", pad_inches=0.02); fig.savefig(p.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig); print("wrote", p.name)


def clean():
    order = ["ca3_v5", "ca3_v4", "fedprox", "normclip", "median", "trimmed", "multikrum"]
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.3), sharey=True, gridspec_kw={"wspace": 0.14})
    for ax, (k, s) in zip(axes, A.CLEAN.items()):
        lo_lim, hi_lim, ticks = (-0.30, 0.15, [-0.2, 0, 0.1]) if k[0] == "T" else (-0.11, 0.035, [-0.1, -0.05, 0])
        ax.axvline(0, color=INK2, lw=0.9, zorder=1); ax.axvline(-0.02, color=INK2, lw=0.8, ls=(0, (2, 2)), zorder=1)
        for i, m in enumerate(order):
            r = A.stat(s, m, "fedavg_n", rq="RQ2"); d, lo, hi = (float(r[x]) for x in ("mean_diff", "ci_lo", "ci_hi"))
            col = {"ca3_v5": BLUE, "ca3_v4": ORANGE}.get(m, GREY); mk = {"ca3_v5": "o", "ca3_v4": "D"}.get(m, "s")
            if d < lo_lim:
                ax.annotate(f"{d:.2f}".replace("-", "−"), (lo_lim, i), xytext=(lo_lim + 0.06, i), va="center", fontsize=6.5, color=INK,
                            arrowprops={"arrowstyle": "-|>", "color": col, "lw": 1.2})
                continue
            ax.plot([max(lo, lo_lim), min(hi, hi_lim)], [i, i], color=col, lw=1.8, zorder=2, solid_capstyle="butt")
            ax.scatter(d, i, s=17, color=col, marker=mk, edgecolor="white", lw=0.6, zorder=3)
            assert hi <= hi_lim and lo >= lo_lim, (k, m, lo, hi)
        ax.set_title(TITLE[k].replace(", ", "\n"), fontsize=7.5, color=INK); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlim(lo_lim, hi_lim); ax.set_xticks(ticks, [f"{x:g}".replace("-", "−") for x in ticks]); ax.tick_params(labelsize=6.5, length=2)
    axes[0].set_yticks(range(len(order)), [A.LABEL[m] for m in order], color=INK, fontsize=7.5); axes[0].invert_yaxis()
    fig.supxlabel("macro-F1 difference to FedAvg (mean over ten seeds, 95% confidence interval)", fontsize=8, y=-0.06, color=INK)
    save(fig, "clean")


def attack():
    cols = ["none"] + list(A.ATTACK); names = ["No attack"] + [x.replace(" ", "\n") for x in A.ATTACK.values()]
    base = {"T": A.CLEAN["T05"], "E": A.CLEAN["E05"]}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"wspace": 0.06}, sharey=True)
    for ax, d, t in zip(axes, "TE", ("(a) TON_IoT", "(b) Edge-IIoTset")):
        X = np.array([[A.values(base[d], m)[:6].mean() if c == "none" else A.values(A.ATK[f"{d}.{c}"], m).mean() for c in cols]
                      for m in A.RULES])
        ax.imshow(X, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                ax.text(j, i, f"{X[i, j]:.2f}", ha="center", va="center", fontsize=7.2, color="white" if X[i, j] > 0.62 else INK,
                        fontweight="bold" if A.RULES[i] == "ca3_v5" else "normal")
        ax.set_xticks(range(len(cols)), names, fontsize=7, color=INK); ax.set_yticks(range(len(A.RULES)), [A.LABEL[m] for m in A.RULES], color=INK)
        ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(A.RULES)), minor=True)
        ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(t, fontsize=8.5, loc="left", color=INK)
    sm = plt.cm.ScalarMappable(cmap=SEQ, norm=plt.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=axes, fraction=0.022, pad=0.015); cb.set_label("mean macro-F1", fontsize=7.5); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=6.5, length=2)
    save(fig, "attack")


def mechanism():
    s = A.CLEAN["TN"]
    recs = {m: sorted((r for r in A.records("v5_main") if r["name"] == f"{s}|{m}"), key=lambda r: r["seed"]) for m in ("ca3_v4", "ca3_v5")}
    r = recs["ca3_v5"][0]; R = len(r["hist"]); rnd = R // 2; h = r["hist"][rnd - 1]
    n = np.array(r["n_reported"], float); L = np.array(h["upd_norms"], float); big = int(np.argmax(r["n_i"]))
    b = size_slope(n, L); c = np.median(L / n ** b)
    assert not r["malicious"] and r["seed"] == 400
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw={"wspace": 0.28})
    xs = np.array([n.min() * 0.85, n.max() * 1.18])
    ax.plot(xs, [np.median(L)] * 2, color=ORANGE, lw=1.6, ls="--", zorder=1, label="CA3-v4 reference: median length")
    ax.plot(xs, c * xs ** b, color=BLUE, lw=1.8, zorder=2, label=rf"CA3-v5 reference: $\hat c\,n^{{\hat b}}$, $\hat b={b:.2f}$")
    ax.scatter(n, L, s=34, color=INK2, edgecolor="white", lw=1, zorder=3, label="site")
    ax.scatter(n[big], L[big], s=52, color=INK, marker="D", edgecolor="white", lw=1, zorder=4, label="largest site")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.minorticks_off()
    xt = [x for x in (500, 1000, 2000, 5000, 10000, 20000, 50000) if xs[0] <= x <= xs[1]]
    ax.set_xticks(xt, [f"{x:,}" for x in xt])
    lo, hi = L.min() * 0.93, c * xs[1] ** b * 1.03; yt = [y for y in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if lo <= y <= hi]
    ax.set_yticks(yt, [f"{y:g}" for y in yt]); ax.set_ylim(lo, hi)
    ax.set_xlabel("reported size $n_i$ (log scale)"); ax.set_ylabel(r"update length $\|\Delta_i\|$ (log scale)")
    ax.set_title(f"(a) one run, round {rnd} of {R}", fontsize=8.5, loc="left", color=INK)
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.46, -0.24), ncol=2, handlelength=2.2, columnspacing=1.2)
    t = np.arange(1, R + 1); W = {}; share = []
    for m, col, mk in (("ca3_v4", ORANGE, "D"), ("ca3_v5", BLUE, "o")):
        w = np.array([[hh["weights"][int(np.argmax(q["n_i"]))] for hh in q["hist"]] for q in recs[m]])
        W[m] = w.mean(0); bx.fill_between(t, w.min(0), w.max(0), color=col, alpha=0.14, lw=0)
        bx.plot(t, W[m], color=col, lw=1.5, marker=mk, ms=3.5)
        bx.text(R + 0.5, W[m][-1] - (0.012 if m == "ca3_v4" else 0), A.LABEL[m], va="center", fontsize=7.5, color=INK)
        share = [max(q["n_i"]) / sum(q["n_i"]) for q in recs[m]]
    bx.axhline(np.mean(share), color=INK2, lw=1.2, ls="--"); bx.text(1, np.mean(share) + 0.008, "FedAvg weight", fontsize=7.5, color=INK)
    bx.axhline(1 / len(n), color=GREY, lw=1, ls=":"); bx.text(R + 0.5, 1 / len(n) + 0.012, "equal weight", fontsize=7.5, color=INK, va="center")
    bx.set_xlim(0.5, R + 5.5); bx.set_ylim(0, 0.38); bx.set_xticks([1, 5, 10, 15, 20])
    bx.set_xlabel("round"); bx.set_ylabel("weight of the largest site"); bx.set_title("(b) all ten seeds", fontsize=8.5, loc="left", color=INK)
    bx.grid(color=GRID, lw=0.6); bx.set_axisbelow(True)
    save(fig, "mechanism")
    print(f"mechanism: seed {r['seed']} round {rnd}, b {b:.3f}, ratio max/median length {L[big]/np.median(L):.2f}, expected ratio "
          f"{c*n[big]**b/np.median(L):.2f}, share {np.mean(share):.3f} ({min(share):.3f}-{max(share):.3f}), v4 {W['ca3_v4'].mean():.3f}, v5 {W['ca3_v5'].mean():.3f}")


def rounds():
    s = A.CLEAN["TN"]; t = np.arange(1, 21)
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    for m, col, mk, ls in (("fedavg_n", INK2, None, "--"), ("normclip", AQUA, "s", "-"), ("ca3_v4", ORANGE, "D", "-"), ("ca3_v5", BLUE, "o", "-")):
        v = A.curves(s, m)
        if m == "ca3_v5":
            ax.fill_between(t, v.min(0), v.max(0), color=col, alpha=0.14, lw=0)
        ax.plot(t, v.mean(0), color=col, lw=1.6, ls=ls, marker=mk, ms=3.5, label=A.LABEL[m], zorder=3 if m == "ca3_v5" else 2)
    ax.axvline(20, color=INK, lw=0.8, ls=":"); ax.text(19.85, 0.03, "test", ha="right", fontsize=7.5, color=INK)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(0.5, 20.4); ax.set_ylim(0, 0.85)
    ax.set_xlabel("round"); ax.set_ylabel("validation macro-F1"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left", ncol=2)
    save(fig, "rounds")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["clean", "attack", "mechanism", "rounds"]:
        globals()[f]()
