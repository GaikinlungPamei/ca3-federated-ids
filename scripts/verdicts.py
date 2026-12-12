"""Apply the success criteria, FIXED before the final runs, to the final suites.

  python scripts/verdicts.py            -> results/stats.csv (every paired test), results/ablation.csv (RQ4),
                                           results/robustness.csv (RQ3), results/tables/verdicts.md (one line per claim)

Rules (fixed in advance, not chosen after seeing results):
  RQ2  CA3 variant vs FedAvg (n_i), per setting: NON-INFERIOR if the lower 95% CI bound of the paired macro-F1
       difference > -0.02 AND the upper 95% CI bound of the benign-FPR difference < +0.02.
  RQ3  per setting x attack: CA3 > FedAvg with Holm-adjusted p < 0.05 under scale and sign_flip (other attacks
       reported); gap to the best robust baseline (median / trimmed / Multi-Krum / normclip, picked by mean test
       macro-F1, which favours the baseline) with its paired CI.
  RQ4  per ablation setting, variant vs CA3-v4: a REMOVED component "matters" if v4 - variant > 0 on macro-F1 or
       rare-class recall with Holm p < 0.05 (Holm over all variant x metric tests in that setting); an ADDED signal
       (with-T, ctx) "adds value" if variant - v4 > 0 the same way. Otherwise: "no measurable effect".
       A significant difference in the OTHER direction is reported as "reverse effect" (description, not a success).
Headline claims need >= 6 paired seeds; with fewer the verdict is INCOMPLETE and nothing is claimed.
p-values: paired t-test (Holm-adjusted within each family); exact Wilcoxon reported alongside.
A run without a test result (diverged) counts as macro-F1 0, rare recall 0, benign FPR 1 (worst case).
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.io import read_results  # noqa: E402
from src.eval.stats import holm, paired_compare  # noqa: E402

CA3 = ["ca3_robust", "ca3_v4", "ca3_ctx", "ca3_v5"]       # ca3_v5: Phase II
TESTED_ATTACKS = ("scale", "sign_flip", "adaptive")   # RQ3/P2 "CA3 > FedAvg" rule; adaptive added for CA3-v5
ROBUST = ["median", "trimmed", "multikrum", "normclip"]
ADDED = {"withT", "ctx"}                      # ablation variants that ADD a signal to v4 (all others remove one)
WORST = {"macro_f1": 0.0, "rare_recall": 0.0, "benign_fpr": 1.0}
MIN_SEEDS = 6
FIELDS = ["rq", "suite", "setting", "method", "reference", "metric", "direction", "n", "mean_diff", "ci_lo", "ci_hi",
          "wins", "losses", "p_t", "p_wilcoxon", "p_holm", "d_z", "verdict"]


def load(suite: str) -> dict:
    """{setting: {method: {seed: test-dict or None}}} using the '<setting>|<method>' run-name convention."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in read_results(ROOT / f"results/fl_{suite}.jsonl"):
        setting, _, meth = r["name"].rpartition("|")
        out[setting][meth][r["seed"]] = r["test"]
    return out


def metric(test, m):
    return WORST[m] if not test or test.get(m) is None else float(test[m])


def compare(rq, suite, setting, cell, meth, ref, m, sign=+1):
    """Paired test of sign*(meth - ref) on metric m over the common seeds; sign=-1 tests 'ref better than meth'."""
    seeds = sorted(set(cell.get(meth, {})) & set(cell.get(ref, {})))
    row = {"rq": rq, "suite": suite, "setting": setting, "method": meth, "reference": ref, "metric": m,
           "direction": f"{'+' if sign > 0 else '-'}({meth} - {ref})", "n": len(seeds)}
    if len(seeds) < 2:
        return {**row, "verdict": "INCOMPLETE"}
    a = [sign * metric(cell[meth][s], m) for s in seeds]; b = [sign * metric(cell[ref][s], m) for s in seeds]
    pc = paired_compare(a, b)
    return {**row, "mean_diff": pc["mean_diff"], "ci_lo": pc["ci95"][0], "ci_hi": pc["ci95"][1], "wins": pc["wins"],
            "losses": pc["losses"], "p_t": pc.get("p_t", 1.0), "p_wilcoxon": pc.get("p_wilcoxon", 1.0),
            "d_z": pc.get("d_z", 0.0)}


def add_holm(rows):
    ok = [r for r in rows if "p_t" in r]
    for r, p in zip(ok, holm([r["p_t"] for r in ok]) if ok else []):
        r["p_holm"] = p
    return rows


def rq2(suite):
    out, lines = [], []
    for setting, cell in sorted(load(suite).items()):
        fam = add_holm([compare("RQ2", suite, setting, cell, m, "fedavg_n", "macro_f1")
                        for m in cell if m != "fedavg_n"])
        fpr = {r["method"]: r for r in (compare("RQ2", suite, setting, cell, m, "fedavg_n", "benign_fpr") for m in CA3 if m in cell)}
        for r in fam:
            if r["method"] in CA3:
                f = fpr[r["method"]]
                if r["n"] < MIN_SEEDS or "ci_lo" not in r or "ci_hi" not in f:
                    r["verdict"] = f["verdict"] = f"INCOMPLETE (n={r['n']})"
                else:
                    ni = r["ci_lo"] > -0.02 and f["ci_hi"] < 0.02
                    sup = ni and r["mean_diff"] > 0 and r.get("p_holm", 1) < 0.05
                    why = ("macro-F1 CI entirely below 0" if r["ci_hi"] < 0 else
                           "benign-FPR margin failed" if r["ci_lo"] > -0.02 else "CI too wide / includes the margin")
                    r["verdict"] = f["verdict"] = (("non-inferior and better" if sup else "non-inferior") if ni
                                                   else f"NOT non-inferior ({why})")   # reason = description only
                lines.append(f"- RQ2 {suite} {setting}: {r['method']} {r['verdict']} (dF1 {r.get('mean_diff', float('nan')):+.3f} "
                             f"[{r.get('ci_lo', float('nan')):+.3f}, {r.get('ci_hi', float('nan')):+.3f}], dFPR upper "
                             f"{f.get('ci_hi', float('nan')):+.3f}, n={r['n']})")
                out.append(f)
            else:
                r.setdefault("verdict", "reported")
        out += fam
    return out, lines


def rq3(suite):
    out, lines = [], []
    for setting, cell in sorted(load(suite).items()):
        attack = setting.rsplit("|", 1)[-1]
        fam = add_holm([compare("RQ3", suite, setting, cell, m, "fedavg_n", "macro_f1") for m in cell if m != "fedavg_n"])
        means = {m: np.mean([metric(t, "macro_f1") for t in cell[m].values()]) for m in ROBUST if m in cell}
        best = max(means, key=means.get) if means else None
        for r in fam:
            if r["method"] in CA3 and attack in TESTED_ATTACKS:
                if r["n"] < MIN_SEEDS:
                    r["verdict"] = f"INCOMPLETE (n={r['n']})"
                else:
                    r["verdict"] = "CA3 > FedAvg" if r["mean_diff"] > 0 and r.get("p_holm", 1) < 0.05 else "not shown"
            else:
                r.setdefault("verdict", "reported")
        out += fam
        for m in CA3:
            if m in cell and best:
                g = compare("RQ3-gap", suite, setting, cell, m, best, "macro_f1")
                g["verdict"] = f"gap to best robust baseline ({best})"
                out.append(g)
                r = next((x for x in fam if x["method"] == m), {})
                lines.append(f"- RQ3 {setting}: {m} vs FedAvg {r.get('mean_diff', float('nan')):+.3f} "
                             f"(p_holm {r.get('p_holm', float('nan')):.3g}) -> {r.get('verdict', '?')}; vs {best} "
                             f"{g.get('mean_diff', float('nan')):+.3f} [{g.get('ci_lo', float('nan')):+.3f}, "
                             f"{g.get('ci_hi', float('nan')):+.3f}], n={g['n']}")
    return out, lines


def rq4(suite):
    out, lines, per_var = [], [], defaultdict(list)
    for setting, cell in sorted(load(suite).items()):
        fam = []
        for v in cell:
            if v == "v4":
                continue
            for m in ("macro_f1", "rare_recall"):        # removed: is v4 better? added: is the variant better?
                fam.append(compare("RQ4", suite, setting, cell, v, "v4", m, sign=+1 if v in ADDED else -1))
        add_holm(fam)
        for r in fam:
            sig = r.get("p_holm", 1) < 0.05
            if r["n"] < MIN_SEEDS:
                r["verdict"] = f"INCOMPLETE (n={r['n']})"
            elif sig and r["mean_diff"] > 0:
                r["verdict"] = "effect"
            elif sig and r["mean_diff"] < 0:                # the rule tests one direction; the other is REPORTED
                r["verdict"] = "reverse effect"                # removed: v4 is worse WITH it; added: it hurts
            else:
                r["verdict"] = "no measurable effect"
            per_var[r["method"]].append(r)
        out += fam
    for v, rs in sorted(per_var.items()):
        hit = [f"{r['setting']} {r['metric']}" for r in rs if r["verdict"] == "effect"]
        rev = [f"{r['setting']} {r['metric']}" for r in rs if r["verdict"] == "reverse effect"]
        inc = any(r["verdict"].startswith("INCOMPLETE") for r in rs)
        what = "adds value" if v in ADDED else "matters"
        txt = f"{what} in {', '.join(hit)}" if hit else ("INCOMPLETE" if inc else "no measurable effect in any setting")
        if rev:
            txt += "; REVERSE effect (" + ("adding it hurts" if v in ADDED else "removing it helps") + f") in {', '.join(rev)}"
        lines.append(f"- RQ4 {v}: {txt}")
    return out, lines


def v5_vs_v4(suite: str, kind: str):
    """P3: CA3-v5 against CA3-v4, one Holm family over all settings of the suite. kind 'clean': "v5 > v4" if the
    mean macro-F1 gain is > 0 with Holm p < 0.05. kind 'attack': "non-inferior to v4" if the lower 95% CI bound of
    (v5 - v4) > -0.02 (the RQ2 margin). Otherwise the verdict says so; fewer than 6 seeds -> INCOMPLETE."""
    fam = [compare("P3", suite, setting, cell, "ca3_v5", "ca3_v4", "macro_f1")
           for setting, cell in sorted(load(suite).items()) if "ca3_v5" in cell and "ca3_v4" in cell]
    add_holm(fam); lines = []
    for r in fam:
        if r["n"] < MIN_SEEDS or "ci_lo" not in r:
            r["verdict"] = f"INCOMPLETE (n={r['n']})"
        elif kind == "clean":
            r["verdict"] = "v5 > v4" if r["mean_diff"] > 0 and r.get("p_holm", 1) < 0.05 else "not shown"
        else:
            r["verdict"] = "non-inferior to v4" if r["ci_lo"] > -0.02 else "NOT non-inferior to v4"
        lines.append(f"- P3 {suite} {r['setting']}: ca3_v5 vs ca3_v4 {r.get('mean_diff', float('nan')):+.3f} "
                     f"[{r.get('ci_lo', float('nan')):+.3f}, {r.get('ci_hi', float('nan')):+.3f}] "
                     f"(p_holm {r.get('p_holm', float('nan')):.3g}, n={r['n']}) -> {r['verdict']}")
    return fam, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", nargs="*", default=["final_main", "final_main_mlp"])
    ap.add_argument("--robust", default="final_robust"); ap.add_argument("--ablation", default="final_ablation")
    ap.add_argument("--out", default=str(ROOT / "results/tables/verdicts.md"), help="markdown verdict file")
    ap.add_argument("--prefix", default="", help="prefix for the stats/robustness/ablation CSV files (Phase II: v5_)")
    a = ap.parse_args()
    rows, md = [], ["# Verdicts against the D3 success criteria (generated by scripts/verdicts.py)", ""]
    for name, fn, suites in [("RQ2 clean aggregation", rq2, a.main), ("RQ3 robustness", rq3, [a.robust]),
                             ("RQ4 ablation (reference CA3-v4)", rq4, [a.ablation])]:
        suites = [s for s in suites if s and s != "none"]
        if not suites:
            continue
        md += [f"## {name}"]
        for s in suites:
            if not (ROOT / f"results/fl_{s}.jsonl").exists():
                md.append(f"- {s}: no results yet"); continue
            r, l = fn(s); rows += r; md += l
        md.append("")
    p3 = [(s, k) for k, ss in (("clean", a.main), ("attack", [a.robust])) for s in ss
          if s and s != "none" and (ROOT / f"results/fl_{s}.jsonl").exists()
          and any("ca3_v5" in cell for cell in load(s).values())]
    if p3:                                                  # only when CA3-v5 runs exist (Phase-I output unchanged)
        md += ["## P3 CA3-v5 vs CA3-v4 (D26)"]
        for s, k in p3:
            r, l = v5_vs_v4(s, k); rows += r; md += l
        md.append("")
    def write(path, rs):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore"); w.writeheader()
            w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rs])
    write(ROOT / f"results/{a.prefix}stats.csv", rows)
    write(ROOT / f"results/{a.prefix}robustness.csv", [r for r in rows if r["rq"].startswith("RQ3")])
    write(ROOT / f"results/{a.prefix}ablation.csv", [r for r in rows if r["rq"] == "RQ4"])
    Path(a.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
