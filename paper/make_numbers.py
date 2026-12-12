"""Write numbers.tex: every result value the paper's text prints, as a LaTeX macro, from the project's result files only.

  python make_numbers.py      -> numbers.tex     (sources: see analysis.py; gamma from configs/ca3_v5_best.json)

Usage in the paper: \\rv{<key>} in text or math. Keys (S = T01, T05, TN, E01, E05; A = T|E . scale|sign_flip|adaptive|labelflip|lie_n):
  mu.<S or A>.<rule>, sd..., fpr...       mean, standard deviation and mean benign FPR over seeds
  P1.<S>.{d,ci,p,w,l,fd,fci,fhi}          CA3-v5 - FedAvg, clean: macro-F1 difference, CI, Holm p, wins, losses; FPR difference, CI, upper bound
  P2.<A>.{d,ci,p,w,l}                     CA3-v5 - FedAvg, attacks
  P3.<S or A>.{d,ci,p,w,l}                CA3-v5 - CA3-v4
  P4.<S or A>.{d,ci,w,l,pw}               CA3-v5 - best robust baseline by mean (pw: exact Wilcoxon, uncorrected)
  me.<S>.<quantity>                       mechanism; ms.<A>.<rule> attacker weight; n.* counts
  st.<S>.<ref>.{r19,r20,avg}[.ci]         post hoc: validation macro-F1 difference CA3-v5 - ref at rounds 19, 20, mean of 11-20
  sw.<S>.<rule>, ph.{odd,even}.*          post hoc: mean change between rounds; natural split by odd/even round
Rounding: 3 decimals; p-values to 2 significant digits, "<0.001" below that. The result files keep full precision.
"""
import json

import analysis as A

M = {}


def put(k, v):
    assert k not in M or M[k] == v, k
    M[k] = v


def num(x, sign=False, d=3):
    return rf"\ensuremath{{{x:+.{d}f}}}" if sign else rf"\ensuremath{{{x:.{d}f}}}"


def ci(lo, hi, d=3):
    return rf"\ensuremath{{[{lo:+.{d}f},\,{hi:+.{d}f}]}}"


def pval(p, sym=r"p_{\mathrm{H}}"):
    p = float(p)
    return rf"\ensuremath{{{sym}<0.001}}" if p < 0.001 else rf"\ensuremath{{{sym}={p:.3f}}}"


def diff(prefix, r):
    put(f"{prefix}.d", num(float(r["mean_diff"]), True))
    put(f"{prefix}.ci", ci(float(r["ci_lo"]), float(r["ci_hi"])))
    put(f"{prefix}.w", str(int(r["wins"]))); put(f"{prefix}.l", str(int(r["losses"]))); put(f"{prefix}.n", str(int(r["n"])))
    if r.get("p_holm") not in (None, ""):
        put(f"{prefix}.p", pval(r["p_holm"]))
    put(f"{prefix}.pw", pval(r["p_wilcoxon"], "p"))


both = {**A.CLEAN, **A.ATK}
for k, s in both.items():
    for m in A.RULES:
        x = A.values(s, m)
        put(f"mu.{k}.{m}", num(x.mean())); put(f"sd.{k}.{m}", num(x.std(ddof=1)))
        put(f"min.{k}.{m}", num(x.min())); put(f"max.{k}.{m}", num(x.max()))
        f = A.values(s, m, "benign_fpr"); put(f"fpr.{k}.{m}", num(f.mean())); put(f"fprmax.{k}.{m}", num(f.max()))
    diff(f"P3.{k}", A.stat(s, "ca3_v5", "ca3_v4", rq="P3"))
    b, g = A.gap_to_best(s)
    diff(f"P4.{k}", g); put(f"P4.{k}.ref", A.LABEL[b])
for k, s in A.CLEAN.items():
    diff(f"P1.{k}", A.stat(s, "ca3_v5", "fedavg_n", rq="RQ2"))
    f = A.stat(s, "ca3_v5", "fedavg_n", "benign_fpr", rq="RQ2")
    put(f"P1.{k}.fd", num(float(f["mean_diff"]), True)); put(f"P1.{k}.fci", ci(float(f["ci_lo"]), float(f["ci_hi"])))
    put(f"P1.{k}.fhi", num(float(f["ci_hi"]), True))
    for m in A.RULES[1:]:
        r = A.stat(s, m, "fedavg_n", rq="RQ2")
        put(f"F.{k}.{m}.d", num(float(r["mean_diff"]), True)); put(f"F.{k}.{m}.ci", ci(float(r["ci_lo"]), float(r["ci_hi"])))
for k, s in A.ATK.items():
    diff(f"P2.{k}", A.stat(s, "ca3_v5", "fedavg_n", rq="RQ3"))

mech, diag = A.mechanism()
for k, s in A.CLEAN.items():
    for q, f in (("corr", "corr_round"), ("slope", "slope_median"), ("r4", "v4_resid_honest"), ("r5", "v5_resid_honest"),
                 ("w", "largest_weight"), ("share", "fedavg_share"), ("nodiv", "w_nodiv"), ("dir", "w_dir"), ("z", "z_big")):
        for rule in ("ca3_v4", "ca3_v5"):
            put(f"me.{k}.{rule}.{q}", num(mech[(s, rule)][f][0], d=2 if q == "z" else 3))
    for q, f in (("slope", "slope_median"), ("corr", "corr_round")):
        put(f"me.{k}.fedprox.{q}", num(mech[(s, "fedprox")][f][0]))
for k, s in A.ATK.items():
    for rule in A.RULES:
        put(f"ms.{k}.{rule}", num(mech[(s, rule)]["mass"][0]))
    for q, f in (("rmal", "v5_resid_malicious"), ("rhon", "v5_resid_honest"), ("cmal", "cos_malicious"), ("chon", "cos_honest")):
        put(f"me.{k}.ca3_v5.{q}", num(mech[(s, "ca3_v5")][f][0], d=2))


def span(prefix, xs, d=2):
    put(prefix + ".lo", num(min(xs), d=d)); put(prefix + ".hi", num(max(xs), d=d))


v5c = [mech[(s, "ca3_v5")] for s in A.CLEAN.values()]
span("me.corr", [x["corr_round"][0] for x in v5c]); span("me.slope", [x["slope_median"][0] for x in v5c])
span("me.r4", [x["v4_resid_honest"][0] for x in v5c]); span("me.r5", [x["v5_resid_honest"][0] for x in v5c])
span("me.w5", [x["largest_weight"][0] for x in v5c], 3); span("me.w4", [mech[(s, "ca3_v4")]["largest_weight"][0] for s in A.CLEAN.values()], 3)
span("me.share", [x["fedavg_share"][0] for x in v5c], 3); span("me.nodiv", [x["w_nodiv"][0] for x in v5c], 3)
fp = [mech[(s, "fedprox")] for s in A.CLEAN.values()]
span("me.fpslope", [x["slope_median"][0] for x in fp])
span("me.massratio", [mech[(s, "ca3_v5")]["mass"][0] / mech[(s, "ca3_v4")]["mass"][0] for s in A.ATK.values()])
for a in ("scale", "sign_flip"):
    span(f"me.rmal.{a}", [mech[(A.ATK[f"{d}.{a}"], "ca3_v5")]["v5_resid_malicious"][0] for d in "TE"])
assert all(mech[(s, "ca3_v5")]["mass"][0] < mech[(s, "ca3_v4")]["mass"][0] for s in A.ATK.values())
assert all(mech[(s, "ca3_v5")]["largest_weight"][0] > mech[(s, "ca3_v4")]["largest_weight"][0] for s in A.CLEAN.values())
clean = list(A.CLEAN.values())
put("n.cleanrounds", f"{sum(diag['rounds'][s] for s in clean):,}".replace(",", "{,}"))
put("n.krumout", f"{sum(diag['rounds'][s] - diag['krum'][s] for s in clean):,}".replace(",", "{,}"))
put("n.capclean", str(diag["cap"][("v5_main", "ca3_v5")])); put("n.capattack", str(diag["cap"][("v5_robust", "ca3_v5")]))
put("n.attackrounds", f"{diag['cap'][('v5_robust', 'ca3_v5', 'rounds')]:,}".replace(",", "{,}"))
put("n.clean", str(len(A.records("v5_main")))); put("n.attack", str(len(A.records("v5_robust"))))
put("n.all", str(len(A.records("v5_main")) + len(A.records("v5_robust"))))
put("n.cuda", str(sum(r["device"] == "cuda" for r in A.records("v5_main")))); put("n.cpu", str(sum(r["device"] == "cpu" for r in A.records("v5_main"))))
assert all(r["device"] == "cpu" for r in A.records("v5_robust"))
assert not any(r["diverged"] for s in ("v5_main", "v5_robust") for r in A.records(s))
params = {r["name"].split("|")[0]: r["n_params"] for r in A.records("v5_main")}
put("n.par.T", f"{params['ton_iot']:,}".replace(",", "{,}")); put("n.par.E", f"{params['edge_iiotset']:,}".replace(",", "{,}"))
sh = A.attacker_shares()
for d, x in sh.items():
    for s, (p, f1) in x.items():
        put(f"as.{d}.{s}", f"{100 * p:.0f}"); put(f"as.{d}.{s}.f", num(f1))
    span(f"as.{d}", [100 * p for p, _ in x.values()], 0)
# round-to-round stability (post hoc; validation macro-F1)
for k, s in A.CLEAN.items():
    for ref in A.REF:
        for q, (m, lo, hi) in A.stability(s, ref).items():
            put(f"st.{k}.{ref}.{q}", num(m, True)); put(f"st.{k}.{ref}.{q}.ci", ci(lo, hi))
    for m in A.RULES:
        put(f"sw.{k}.{m}", num(A.swing(s, m)))
for p, x in A.phases().items():
    for q, v in x.items():
        put(f"ph.{p}.{q}", num(v, d=2 if q in ("z", "dir", "len") else 3))
v = A.curves(A.CLEAN["TN"], "ca3_v5")
put("st.up", str(int((v[:, 19] > v[:, 18]).sum()))); assert M["st.up"] == "10"
put("st.r19", num(v[:, 18].mean())); put("st.r20", num(v[:, 19].mean()))
others = [A.swing(s, "ca3_v5") for k, s in A.CLEAN.items() if k != "TN"]
span("sw.other", others, 3)
for a in ("sign_flip", "adaptive"):                                # P2 passes do not depend on the last round
    for d in "TE":
        assert all(lo > 0 for _, lo, _ in A.stability(A.ATK[f"{d}.{a}"]).values()), (d, a)
span("sw.attack", [A.swing(s, "ca3_v5") for s in A.ATK.values()], 3)

# device check (not a criterion): P1 readings on the all-CPU seeds and without the mixed-device seed
cell = A.cells("v5_main")
for tag, keep in (("cpu", set(range(403, 410))), ("no402", set(range(400, 410)) - {402})):
    for k, s in A.CLEAN.items():
        sub = {m: {q: t for q, t in d.items() if q in keep} for m, d in cell[s].items()}
        r = A.verdicts.compare("x", "v5_main", s, sub, "ca3_v5", "fedavg_n", "macro_f1")
        f = A.verdicts.compare("x", "v5_main", s, sub, "ca3_v5", "fedavg_n", "benign_fpr")

        def reading(r, f):
            lo, hi = float(r["ci_lo"]), float(r["ci_hi"])
            return "pass" if lo > -0.02 and float(f["ci_hi"]) < 0.02 else "worse" if hi < 0 else "inconclusive" if lo <= -0.02 and hi >= 0 else "other"
        full = reading(A.stat(s, "ca3_v5", "fedavg_n", rq="RQ2"), A.stat(s, "ca3_v5", "fedavg_n", "benign_fpr", rq="RQ2"))
        assert reading(r, f) == full, (tag, k, full, reading(r, f))          # the paper says no reading changes
        if tag == "cpu":
            put(f"rd.{k}", full)
# statements made in words in sections/results.tex and sections/discussion.tex
mean = {k: {m: A.values(s, m).mean() for m in A.RULES} for k, s in both.items()}
assert [max(A.RULES, key=mean[k].get) for k in A.CLEAN] == ["fedprox", "fedavg_n", "fedprox", "fedprox", "fedprox"]
assert all(min(A.RULES, key=mean[k].get) == "multikrum" for k in A.CLEAN)
assert all(A.gap_to_best(A.CLEAN[k])[0] == "normclip" for k in A.CLEAN)
assert all(A.values(A.ATK[f"E.{a}"], "fedavg_n", "benign_fpr").min() == 1.0 for a in ("sign_flip", "adaptive"))
dir_rules = [k for k in A.CLEAN if k != "TN"]
assert all(abs(mean[k]["normclip"] - mean[k]["fedavg_n"]) == min(abs(mean[k][m] - mean[k]["fedavg_n"]) for m in A.RULES[2:]) for k in dir_rules)
p4 = {k: A.gap_to_best(s)[1] for k, s in both.items()}
assert all(float(p4[k]["ci_lo"]) < 0 < float(p4[k]["ci_hi"]) for k in A.ATK)
assert [k for k in A.CLEAN if float(p4[k]["ci_hi"]) < 0] == ["T01", "T05"]
assert sum(A.stat(s, "ca3_v5", "ca3_v4", rq="P3")["verdict"] == "non-inferior to v4" for s in A.ATK.values()) == 8
below = [A.stability(s)["avg"] for s in A.CLEAN.values()]
assert all(m < 0 for m, _, _ in below) and sum(hi < 0 for _, _, hi in below) == 4
ratio = {k: mech[(s, "ca3_v5")]["mass"][0] / mech[(s, "ca3_v4")]["mass"][0] for k, s in A.ATK.items()}
assert set(sorted(ratio, key=ratio.get)[-2:]) == {"T.adaptive", "E.adaptive"}
drop = {k: mech[(s, "ca3_v4")]["mass"][0] - mech[(s, "ca3_v5")]["mass"][0] for k, s in A.ATK.items()}
assert max(drop, key=drop.get) == "T.lie_n"
stand = ["median", "trimmed", "multikrum", "ca3_v4", "ca3_v5"]         # rules that keep working under the adaptive attack
span("wd.T", [mean["T.adaptive"][m] for m in stand], 3); span("wd.E", [mean["E.adaptive"][m] for m in stand], 3)
gap = {k: max(mean[k][m] for m in stand) - mean[k]["ca3_v5"] for k in A.CLEAN}
assert [k for k in gap if gap[k] == 0] == ["T01", "T05", "TN"] and max(gap.values()) < 0.0015, gap
late = {k: {m: A.curves(s, m)[:, 10:].mean() for m in stand} for k, s in A.CLEAN.items()}
assert max(max(late[k].values()) - late[k]["ca3_v5"] for k in late) < 0.0015
assert max(mean["T.adaptive"], key=mean["T.adaptive"].get) == "ca3_v5"
for d in "TE":                                                         # norm bounding under scaling and label flipping
    assert max(mean[f"{d}.scale"], key=mean[f"{d}.scale"].get) == "normclip", mean[f"{d}.scale"]
    assert all(max(mean[f"{d}.{a}"].values()) - mean[f"{d}.{a}"]["normclip"] < 0.01 for a in ("scale", "labelflip"))
seeds = {}
for r in A.records("v5_main"):
    seeds.setdefault(r["seed"], set()).add(r["device"])
assert [q for q, x in sorted(seeds.items()) if x == {"cpu"}] == list(range(403, 410)) and seeds[402] == {"cpu", "cuda"}

put("gamma", f"{json.loads((A.REPO / 'configs/ca3_v5_best.json').read_text())['gamma']:g}")
counts = {x: sum(M[f"rd.{k}"] == x for k in A.CLEAN) for x in ("pass", "inconclusive", "worse")}
assert counts == {"pass": 2, "inconclusive": 2, "worse": 1}, counts         # wording of abstract and Section 6.1

lines = ["% Generated by make_numbers.py from iot-fl-ids/results; do not edit by hand.", "\\makeatletter"]
lines += [f"\\expandafter\\def\\csname rv@{k}\\endcsname{{{v}}}" for k, v in sorted(M.items())]
lines += ["\\makeatother", ""]
(A.HERE / "numbers.tex").write_text("\n".join(lines), encoding="utf-8")
print(f"wrote {len(M)} macros; readings", {k: M[f"rd.{k}"] for k in A.CLEAN})
