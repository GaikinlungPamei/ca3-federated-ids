"""Study 2 outputs for the journal paper, from the result files only (see study2.py). Study 1 files are not touched.

  python make_study2.py   -> numbers2.tex (macros s2.*), tables/tab_s2clean.tex, tab_s2attack.tex, tab_s2swing.tex,
                             figures/fig_s2.pdf + .png
Keys (S = T01, T05, TN, E01, E05; A = T|E . scale|sign_flip|adaptive|labelflip|lie_n; R = rule):
  s2.S1.{d,ci,lower,n}                 S1: swing(CA3-v6) - swing(CA3-v5), natural split; lower = seeds where v6 swings less
  s2.S2.<S>.{d,ci,p,w,n,fd,fci,read}   S2: CA3-v6 - FedAvg, clean (macro-F1, Holm p, wins; benign FPR; reading)
  s2.S3a.<A>.{d,ci,p}, s2.S3b.<A>.{d,ci}
  s2.D.<S or A>.<R>.{d,ci}             descriptive: CA3-v6 - R
  s2.mu.<S or A>.<R>, s2.fpr...         mean test macro-F1 and benign FPR over seeds
  s2.sw.<S>.<R>                         mean change per round (validation, rounds 11 to the last)
  s2.par.<R>.{even,odd}, s2.bw.<R>.{lv,ch}, s2.h.TN.<R>.{r20,r19}[.ci], s2.va.TN.<R>[.ci]   natural split, not registered
  s2.pi.<scenario>.<variant>.{level,swing}   pilot (validation, tuning seeds); s2.pw.<S> expected half-width from Study 1
Statements made in words in the paper are asserted below; a changed result stops the script instead of changing the text.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import study2 as S  # noqa: E402

M = {}


def put(k, v):
    assert k.startswith("s2.") and (k not in M or M[k] == v), k
    M[k] = v


def num(x, sign=False, d=3):
    return rf"\ensuremath{{{x:+.{d}f}}}" if sign else rf"\ensuremath{{{x:.{d}f}}}"


def ci(lo, hi, d=3):
    return rf"\ensuremath{{[{lo:+.{d}f},\,{hi:+.{d}f}]}}"


def pval(p):
    return r"\ensuremath{p_{\mathrm{H}}<0.001}" if p < 0.001 else rf"\ensuremath{{p_{{\mathrm{{H}}}}={p:.3f}}}"


def diff(prefix, r):
    put(prefix + ".d", num(r["mean"], True)); put(prefix + ".ci", ci(r["lo"], r["hi"]))


CL, AT = S.CLEAN, S.ATK
both = {**CL, **AT}

# ------------------------------------------------------------------ counts, devices, memory
dev = S.devices()
n_clean, n_att = sum(dev["v6_main"].values()), sum(dev["v6_robust"].values())
assert (n_clean, n_att) == (200, 240) and dev["v6_robust"] == {"cpu": 240}, dev
put("s2.n.clean", str(n_clean)); put("s2.n.attack", str(n_att)); put("s2.n.all", str(n_clean + n_att))
put("s2.n.cuda", str(dev["v6_main"]["cuda"])); put("s2.n.cpu", str(dev["v6_main"]["cpu"]))
assert not any(r["diverged"] for st in both.values() for m in S.RULES[S.suite_of(st)] for r in S.runs(st, m))
put("s2.rho", f"{S.rho():g}")

# ------------------------------------------------------------------ registered criteria
s1 = S.stat("S1", CL["TN"], "ca3_v5", "swing")
diff("s2.S1", s1); put("s2.S1.lower", str(int(s1["losses"]))); put("s2.S1.n", str(int(s1["n"])))
assert s1["hi"] < 0                                                      # S1 met
read = {}
for k, st in CL.items():
    r, f = S.stat("S2", st, "fedavg_n"), S.stat("S2", st, "fedavg_n", "fpr")
    diff(f"s2.S2.{k}", r); put(f"s2.S2.{k}.p", pval(r["p_holm"])); put(f"s2.S2.{k}.w", str(int(r["wins"])))
    put(f"s2.S2.{k}.n", str(int(r["n"]))); put(f"s2.S2.{k}.fd", num(f["mean"], True)); put(f"s2.S2.{k}.fci", ci(f["lo"], f["hi"]))
    read[k] = S.s2_reading(st); put(f"s2.S2.{k}.read", read[k])
assert read == {"T01": "inconclusive", "T05": "non-inferior", "TN": "inconclusive", "E01": "worse", "E05": "non-inferior"}, read
put("s2.S2.count", str(sum(v.startswith("non-inferior") for v in read.values())))
t05, e01, tn = S.stat("S2", CL["T05"], "fedavg_n"), S.stat("S2", CL["E01"], "fedavg_n"), S.stat("S2", CL["TN"], "fedavg_n", "fpr")
assert t05["hi"] < 0 and t05["p_holm"] < 0.05                           # inside the margin, yet significantly lower
assert -0.001 < e01["hi"] < 0                                            # worse, with an upper bound just below zero
assert tn["hi"] < 0                                                      # natural split: fewer benign false alarms
assert S.stat("S2", CL["T01"], "fedavg_n", "fpr")["hi"] >= 0.02         # ToN 0.1 also misses the benign-FPR margin
put("s2.S2.E01.hi", num(e01["hi"], True, 4))
assert int(t05["losses"]) == 10; put("s2.S2.T05.l", str(int(t05["losses"])))  # FedAvg ahead on every seed
tnf1 = S.stat("S2", CL["TN"], "fedavg_n")
put("s2.S2.TN.hw", num((tnf1["hi"] - tnf1["lo"]) / 2)); assert (tnf1["hi"] - tnf1["lo"]) / 2 > S.study1_halfwidth(CL["TN"])
s3a = {k: S.stat("S3a", st, "fedavg_n") for k, st in AT.items() if st.endswith(S.TESTED)}
assert len(s3a) == 4 and all(r["mean"] > 0 and r["p_holm"] < 0.05 for r in s3a.values())
for k, r in s3a.items():
    diff(f"s2.S3a.{k}", r); put(f"s2.S3a.{k}.p", pval(r["p_holm"]))
put("s2.S3a.lo", num(min(r["mean"] for r in s3a.values()), True)); put("s2.S3a.hi", num(max(r["mean"] for r in s3a.values()), True))
put("s2.S3a.pmax", f"{max(r['p_holm'] for r in s3a.values()):.3f}")
s3b = {k: S.stat("S3b", st, "ca3_v5") for k, st in AT.items()}
assert all(r["lo"] > -0.02 for r in s3b.values())                       # S3b 10 of 10
assert all(r["lo"] < 0 < r["hi"] for r in s3b.values())                  # abstract: "without loss against CA3-v5"
for k, r in s3b.items():
    diff(f"s2.S3b.{k}", r)
put("s2.S3b.minlo", num(min(r["lo"] for r in s3b.values()), True))

# ------------------------------------------------------------------ descriptive comparisons and means
for k, st in both.items():
    for m in S.RULES[S.suite_of(st)]:
        put(f"s2.mu.{k}.{m}", num(S.values(st, m).mean())); put(f"s2.fpr.{k}.{m}", num(S.values(st, m, "benign_fpr").mean()))
        if m != "ca3_v6":
            diff(f"s2.D.{k}.{m}", S.stat("descriptive", st, m))
dv5 = {k: S.stat("descriptive", st, "ca3_v5") for k, st in CL.items()}
assert all(r["lo"] < 0 < r["hi"] for r in dv5.values())                 # memory: no detectable change of the clean level
put("s2.D.v5.max", num(max(abs(r["mean"]) for k, r in dv5.items() if k != "TN")))
assert S.stat("descriptive", CL["TN"], "normclip")["hi"] < 0             # natural split: below norm bounding
mk = {k: S.stat("descriptive", st, "multikrum") for k, st in AT.items()}
sep = {k: ("+" if r["lo"] > 0 else "-") for k, r in mk.items() if r["lo"] > 0 or r["hi"] < 0}
assert sep == {"T.adaptive": "-", "T.labelflip": "+", "E.lie_n": "+"}, sep
assert mk["E.adaptive"]["mean"] < 0 < mk["E.adaptive"]["hi"]
sc = {d: S.stat("descriptive", AT[f"{d}.scale"], "fedavg_n") for d in "TE"}
assert sc["T"]["lo"] < 0 < sc["T"]["hi"] and sc["E"]["lo"] > 0

# ------------------------------------------------------------------ stability (natural split; descriptive)
sw = {k: {m: S.swing(st, m) for m in S.RULES["v6_main"]} for k, st in CL.items()}
for k in CL:
    for m, x in sw[k].items():
        put(f"s2.sw.{k}.{m}", num(x))
assert sw["TN"]["ca3_v6"] > sw["TN"]["fedavg_n"] > sw["TN"]["normclip"]  # v6 still changes more per round than FedAvg
put("s2.sw.other.max", num(max(x for k in CL if k != "TN" for x in sw[k].values())))
assert max(x for k in CL if k != "TN" for x in sw[k].values()) < sw["TN"]["normclip"]
assert all(abs(sw[k]["ca3_v6"] - sw[k]["ca3_v5"]) < 0.01 for k in CL if k != "TN")  # elsewhere the memory changes little
par = {m: S.parity(CL["TN"], m) for m in ("fedavg_n", "ca3_v5", "ca3_v6")}
for m, x in par.items():
    put(f"s2.par.{m}.even", num(x["even"])); put(f"s2.par.{m}.odd", num(x["odd"]))
assert par["ca3_v5"]["even"] - par["ca3_v5"]["odd"] > 0.2 and abs(par["ca3_v6"]["even"] - par["ca3_v6"]["odd"]) < 0.01
bw = {m: S.big_weight(CL["TN"], m) for m in ("fedavg_n", "normclip", "ca3_v5", "ca3_v6")}
for m, (lv, ch) in bw.items():
    put(f"s2.bw.{m}.lv", num(lv)); put(f"s2.bw.{m}.ch", num(ch))
assert bw["ca3_v6"][1] < bw["ca3_v5"][1] / 4 and abs(bw["ca3_v6"][0] - bw["ca3_v5"][0]) < 0.01 and bw["fedavg_n"][0] > bw["ca3_v6"][0] + 0.1
h = {m: S.halves(CL["TN"], m) for m in ("ca3_v5", "ca3_v6", "normclip")}
for m, x in h.items():
    for last, (mn, lo, hi, n) in x.items():
        assert n == 5
        put(f"s2.h.TN.{m}.r{last}", num(mn, True)); put(f"s2.h.TN.{m}.r{last}.ci", ci(lo, hi))
assert h["ca3_v5"][19][2] < 0 and h["ca3_v5"][20][1] < 0 < h["ca3_v5"][20][2]
va = {m: S.val_avg(CL["TN"], m) for m in ("ca3_v5", "ca3_v6", "normclip")}
for m, (mn, lo, hi) in va.items():
    put(f"s2.va.TN.{m}", num(mn, True)); put(f"s2.va.TN.{m}.ci", ci(lo, hi))
assert va["ca3_v6"][2] < 0 and va["ca3_v5"][2] < 0 and va["normclip"][1] > 0

# ------------------------------------------------------------------ pilot (validation, tuning seeds) and expected widths
pi = S.pilot()
SC = {"nat": "ton_iot|natural|clean", "sign": "ton_iot|a=0.5|sign_flip", "adapt": "ton_iot|a=0.5|adaptive", "low": "ton_iot|a=0.1|clean"}
VAR = {"v5": "ca3_v5", "v6": "v6_r0.5", "v6q": "v6_r0.25", "g0": "gamma0", "nc": "normclip", "fa": "fedavg_n"}
for a, sname in SC.items():
    for b, vname in VAR.items():
        if (sname, vname) in pi:
            put(f"s2.pi.{a}.{b}.level", num(pi[(sname, vname)]["level"])); put(f"s2.pi.{a}.{b}.swing", num(pi[(sname, vname)]["swing"]))
assert S.rho() == 0.5 and pi[(SC["nat"], "v6_r0.5")]["level"] > pi[(SC["nat"], "v6_r0.25")]["level"]
assert pi[(SC["nat"], "fedavg_n")]["level"] > pi[(SC["nat"], "v6_r0.5")]["level"]
for k, st in CL.items():
    put(f"s2.pw.{k}", num(S.study1_halfwidth(st)))
assert sorted(CL, key=lambda k: S.study1_halfwidth(CL[k]))[-3:] == ["E01", "T01", "TN"]
assert all(S.study1_halfwidth(CL[k]) > 0.02 for k in ("E01", "T01", "TN"))   # wider than the margin: expected to fail S2
for d in "TE":                                                          # Study 1: Multi-Krum the strongest robust baseline
    assert all(S.A.best_robust(S.A.ATK[f"{d}.{a}"]) == "multikrum" for a in S.TESTED)
assert S.A.best_robust(CL["TN"]) == "normclip" and all(S.A.gap_to_best(st)[0] == "normclip" for st in CL.values())
below = [S.curves(CL["TN"], "ca3_v6").mean(0)[i] < min(S.curves(CL["TN"], m).mean(0)[i] for m in ("fedavg_n", "normclip")) for i in range(19)]
assert all(below)                                                       # caption of fig_s2: below both in every round

lines = ["% Generated by make_study2.py from iot-fl-ids/results; do not edit by hand.", "\\makeatletter"]
lines += [f"\\expandafter\\def\\csname rv@{k}\\endcsname{{{v}}}" for k, v in sorted(M.items())]
(S.A.HERE / "numbers2.tex").write_text("\n".join(lines + ["\\makeatother", ""]), encoding="utf-8")
print(f"wrote {len(M)} macros; S2 readings {read}")


# ------------------------------------------------------------------ tables
def s(x):
    return f"${x:+.3f}$"


def c(lo, hi):
    return f"$[{lo:+.3f},\\,{hi:+.3f}]$"


def write(name, spec, rows):
    body = ["% Generated by make_study2.py; do not edit by hand.", f"\\begin{{tabular}}{{{spec}}}", "\\toprule"] + rows + ["\\bottomrule", "\\end{tabular}", ""]
    (S.A.HERE / "tables").mkdir(exist_ok=True)
    (S.A.HERE / "tables" / name).write_text("\n".join(body), encoding="utf-8")


def means(st, rules):
    """Mean of each rule; every mean that equals the highest at three decimals is in bold."""
    mu = [f"{S.values(st, m).mean():.3f}" for m in rules]; top = max(mu, key=float)
    return " & ".join((f"\\textbf{{{x}}}" if x == top else x) for x in mu)


R = S.RULES["v6_main"]
rows = ["& \\multicolumn{4}{c}{Mean test macro-F1} & \\multicolumn{3}{c}{CA3-v6 minus FedAvg (S2)} & CA3-v6 minus CA3-v5 \\\\",
        "Setting & FedAvg & Norm b. & CA3-v5 & CA3-v6 & $\\Delta$ macro-F1 [95\\% CI] & $\\Delta$ benign FPR [95\\% CI] & Reading & $\\Delta$ macro-F1 [95\\% CI] \\\\",
        "\\midrule"]
for k, st in CL.items():
    r, f, v = S.stat("S2", st, "fedavg_n"), S.stat("S2", st, "fedavg_n", "fpr"), dv5[k]
    rows.append(f"{S.CLEAN_LABEL[k]} & {means(st, R)} & {s(r['mean'])} {c(r['lo'], r['hi'])} & {s(f['mean'])} {c(f['lo'], f['hi'])} & "
                f"{read[k]} & {s(v['mean'])} {c(v['lo'], v['hi'])} \\\\")
write("tab_s2clean.tex", "lccccccll", rows)

R = S.RULES["v6_robust"]
rows = ["& \\multicolumn{4}{c}{Mean test macro-F1} & \\multicolumn{3}{c}{CA3-v6 minus} \\\\",
        "Attack & FedAvg & Multi-Krum & CA3-v5 & CA3-v6 & FedAvg (S3a) & CA3-v5 (S3b) & Multi-Krum \\\\", "\\midrule"]
for d, name in (("T", "TON\\_IoT"), ("E", "Edge-IIoTset")):
    rows.append(f"\\multicolumn{{8}}{{l}}{{\\emph{{{name}}}}} \\\\")
    for a, lab in S.ATTACK.items():
        k = f"{d}.{a}"; st = AT[k]; fa, v5, m = S.stat("descriptive", st, "fedavg_n"), s3b[k], mk[k]
        star = "$^{\\ast}$" if k in s3a else ""
        rows.append(f"{lab} & {means(st, R)} & {s(fa['mean'])} {c(fa['lo'], fa['hi'])}{star} & {s(v5['mean'])} {c(v5['lo'], v5['hi'])}$^{{\\circ}}$ & "
                    f"{s(m['mean'])} {c(m['lo'], m['hi'])} \\\\")
    if d == "T":
        rows.append("\\midrule")
write("tab_s2attack.tex", "lccccccc", rows)

rows = ["Setting & FedAvg & Norm bounding & CA3-v5 & CA3-v6 \\\\", "\\midrule"]
for k in CL:
    rows.append(f"{S.CLEAN_LABEL[k]} & " + " & ".join(f"{sw[k][m]:.3f}" for m in S.RULES["v6_main"]) + " \\\\")
write("tab_s2swing.tex", "lcccc", rows)

# ------------------------------------------------------------------ figure: natural split, rounds 1-19, all ten seeds
BLUE, AQUA, YELLOW = "#257de0", "#00b894", "#f2a600"                    # v5 and norm bounding as in Study 1; v6 = next slot
INK, INK2, GREY, GRID = "#191919", "#666666", "#8c8c8c", "#e6e6e6"
plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "font.family": "serif",
                     "mathtext.fontset": "dejavuserif", "pdf.fonttype": 42, "axes.unicode_minus": True})
STY = {"fedavg_n": (INK2, None, "--"), "normclip": (AQUA, "s", "-"), "ca3_v5": (BLUE, "o", "-"), "ca3_v6": (YELLOW, "^", "-")}
st, t = CL["TN"], np.arange(1, 20)
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.32, "width_ratios": [1.15, 1]})
for m in ("fedavg_n", "normclip", "ca3_v5", "ca3_v6"):
    col, mkr, ls = STY[m]; v = S.curves(st, m)
    if m == "ca3_v6":
        ax.fill_between(t, v.min(0), v.max(0), color=col, alpha=0.16, lw=0)
    ax.plot(t, v.mean(0), color=col, lw=1.6, ls=ls, marker=mkr, ms=3.5, mec="white", mew=0.5, label=S.LABEL[m], zorder=3 if m == "ca3_v6" else 2)
ax.set_xticks([1, 5, 10, 15, 19]); ax.set_xlim(0.5, 19.5); ax.set_ylim(0, 0.85)
ax.set_xlabel("round"); ax.set_ylabel("validation macro-F1"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_title("(a) validation score, mean of ten seeds", fontsize=8.5, loc="left", color=INK)
ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)
ends = {}
for m in ("ca3_v5", "ca3_v6"):
    col, mkr, _ = STY[m]; w = S.big_curves(st, m)
    bx.plot(t, w.mean(0), color=col, lw=1.6, marker=mkr, ms=3.5, mec="white", mew=0.5, zorder=3)
    ends[m] = float(w.mean(0)[-1])
lo_m, hi_m = sorted(ends, key=ends.get)                                   # label of the higher end goes on top
mid, gap = (ends[lo_m] + ends[hi_m]) / 2, max(0.03, ends[hi_m] - ends[lo_m])  # >= 0.03: two 7.5 pt lines never touch
for m, y in ((hi_m, mid + gap / 2), (lo_m, mid - gap / 2)):
    bx.text(19.6, y, S.LABEL[m], fontsize=7.5, color=INK, va="center")
fa = S.big_curves(st, "fedavg_n")
assert np.allclose(fa, fa[0, 0])                                          # FedAvg: the same share in every round and seed
bx.hlines(fa[0, 0], 0.5, 19.3, color=INK2, lw=1, ls="--"); bx.text(19.6, fa[0, 0], "FedAvg", fontsize=7.5, color=INK, va="center")
bx.hlines(0.1, 0.5, 19.3, color=GREY, lw=1, ls=":"); bx.text(19.6, 0.1, "equal weight", fontsize=7.5, color=INK, va="center")
bx.set_xlim(0.5, 24.5); bx.set_ylim(0, 0.38); bx.set_xticks([1, 5, 10, 15, 19])
bx.set_xlabel("round"); bx.set_ylabel("weight of the largest site"); bx.grid(color=GRID, lw=0.6); bx.set_axisbelow(True)
bx.set_title("(b) weight of the largest site, mean of ten seeds", fontsize=8.5, loc="left", color=INK)
p = S.A.HERE / "figures" / "fig_s2.pdf"
p.parent.mkdir(exist_ok=True)
fig.savefig(p, bbox_inches="tight", pad_inches=0.02); fig.savefig(p.with_suffix(".png"), dpi=200, bbox_inches="tight"); plt.close(fig)
print("wrote", p.name, "and tables tab_s2clean, tab_s2attack, tab_s2swing")
