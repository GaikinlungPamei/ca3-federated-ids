"""Study 2 (CA3-v6): apply the success criteria FIXED before the final runs to the suites v6_main and v6_robust. Refuses an incomplete grid, so
nothing can be judged half-way.

  python scripts/verdicts_v6.py   -> results/tables/verdicts_v6.md, results/v6_stats.csv (every paired test)

Score = test macro-F1 after a run's last round (20 for half of the seeds, 19 for the other half), read once per run; a run
without a test result counts as macro-F1 0 and benign FPR 1. All differences are paired by seed, with 95% t intervals.
  S1  stability   natural split: swing(v6) - swing(v5) has its interval below 0; swing = mean |change| of VALIDATION macro-F1
                  between successive rounds from 11 to the last. A diverged v6 run: not met. A diverged v5 run: pair dropped.
  S2  clean       per setting, v6 - FedAvg: "non-inferior" if the macro-F1 interval is above -0.02 and the benign-FPR interval
                  below +0.02; "and better" if also mean > 0 with Holm p < 0.05 (Holm over the 5 settings). Otherwise "worse"
                  (macro-F1 interval below 0), "inconclusive", or "benign-FPR margin failed". Headline: count out of 5.
  S3a attacks     sign_flip and adaptive on both datasets: v6 > FedAvg, mean > 0 with Holm p < 0.05 (Holm over the 4 tests).
  S3b attacks     all 10 attack settings: v6 non-inferior to v5 (macro-F1 interval above -0.02). Headline: count out of 10.
Every criterion is reported. The other columns (other rules, the two halves of the seeds) are descriptive.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_fl import suites  # noqa: E402
from scripts.verdicts import metric  # noqa: E402
from src.common.io import read_results  # noqa: E402
from src.eval.stats import holm, paired_compare  # noqa: E402

NAT, MARGIN, TESTED = "ton_iot|natural|gat_res", 0.02, ("sign_flip", "adaptive")


def load(suite: str) -> dict:
    """{setting: {method: {seed: record}}}; stops unless the file holds exactly the frozen jobs, once each."""
    recs = read_results(ROOT / f"results/fl_{suite}.jsonl"); jobs = {(j["name"], j["seed"]): j["cfg"] for j in suites(suite)}
    n = Counter((r["name"], r["seed"]) for r in recs)
    missing, extra = [k for k in jobs if k not in n], [k for k, c in n.items() if c > 1 or k not in jobs]
    if missing or extra:
        raise SystemExit(f"{suite}: {len(missing)} of {len(jobs)} runs missing, {len(extra)} repeated or unknown "
                         f"(e.g. {(missing + extra)[0]}); nothing written")
    out = defaultdict(lambda: defaultdict(dict))
    for r in recs:
        cfg = jobs[(r["name"], r["seed"])]
        if any(r["config"].get(k) != v for k, v in cfg.items()) or not (r["diverged"] or len(r["hist"]) == cfg["rounds"]):
            raise SystemExit(f"{suite}: {r['name']} seed {r['seed']} differs from the frozen job; nothing written")
        setting, _, meth = r["name"].rpartition("|"); out[setting][meth][r["seed"]] = r
    return out


def f1(r):
    return metric(r["test"], "macro_f1")


def fpr(r):
    return metric(r["test"], "benign_fpr")


def swing(r):
    """Mean |change| of validation macro-F1 between successive rounds, from round 11 to the last."""
    return float(np.abs(np.diff([h["val_macro_f1"] for h in r["hist"][10:]])).mean())


def compare(rows, tag, setting, cell, a, b, of=f1, seeds=None):
    """Paired a - b over the seeds; the row is also kept for the CSV."""
    seeds = sorted(cell[a]) if seeds is None else seeds
    pc = paired_compare([of(cell[a][s]) for s in seeds], [of(cell[b][s]) for s in seeds])
    r = {"test": tag, "setting": setting, "method": a, "reference": b, "measure": of.__name__, "n": pc["n"], "mean": pc["mean_diff"],
         "lo": pc["ci95"][0], "hi": pc["ci95"][1], "wins": pc["wins"], "losses": pc["losses"], "p_t": pc.get("p_t", 1.0),
         "p_wilcoxon": pc.get("p_wilcoxon", 1.0)}
    rows.append(r)
    return r


def add_holm(fam):
    for r, p in zip(fam, holm([r["p_t"] for r in fam])):
        r["p_holm"] = p
    return fam


def s2_word(d, f):
    if d["lo"] > -MARGIN:
        if f["hi"] >= MARGIN:
            return "benign-FPR margin failed"
        return "non-inferior and better" if d["mean"] > 0 and d["p_holm"] < 0.05 else "non-inferior"
    return "worse" if d["hi"] < 0 else "inconclusive"


def txt(r):
    return f"{r['mean']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"


def table(rows, cells, other):
    """Descriptive: mean score of every rule, v6 against each, and v6 - FedAvg for last round 20 / last round 19 apart."""
    L = [f"| Setting | FedAvg | {other} | CA3-v5 | CA3-v6 | v6 - FedAvg | v6 - {other} | v6 - v5 | v6 - FedAvg, last round 20 / 19 |", "|---|" + "---|" * 8]
    for sc, c in sorted(cells.items()):
        half = [np.mean([f1(c["ca3_v6"][s]) - f1(c["fedavg_n"][s]) for s in c["ca3_v6"] if c["ca3_v6"][s]["config"]["rounds"] == t]) for t in (20, 19)]
        L.append(f"| {sc.replace('|', ' ')} | " + " | ".join(f"{np.mean([f1(x) for x in c[m].values()]):.3f}" for m in ("fedavg_n", other, "ca3_v5", "ca3_v6"))
                 + " | " + " | ".join(txt(compare(rows, "descriptive", sc, c, "ca3_v6", m)) for m in ("fedavg_n", other, "ca3_v5"))
                 + f" | {half[0]:+.3f} / {half[1]:+.3f} |")
    return L


def main() -> dict:
    clean, att = load("v6_main"), load("v6_robust")
    rows, R = [], {}
    c = clean[NAT]
    pairs = [s for s in sorted(c["ca3_v6"]) if not c["ca3_v5"][s]["diverged"]]
    dead = [s for s in pairs if c["ca3_v6"][s]["diverged"]]
    s1 = compare(rows, "S1", NAT, c, "ca3_v6", "ca3_v5", swing, pairs) if not dead else None
    R["S1"] = "met" if s1 and s1["hi"] < 0 else "not met"

    fam = add_holm([compare(rows, "S2", sc, cell, "ca3_v6", "fedavg_n") for sc, cell in sorted(clean.items())])
    alarm = {sc: compare(rows, "S2", sc, cell, "ca3_v6", "fedavg_n", fpr) for sc, cell in clean.items()}
    R["S2"] = {r["setting"]: s2_word(r, alarm[r["setting"]]) for r in fam}

    s3a = add_holm([compare(rows, "S3a", sc, cell, "ca3_v6", "fedavg_n") for sc, cell in sorted(att.items()) if sc.endswith(TESTED)])
    R["S3a"] = {r["setting"]: "CA3-v6 > FedAvg" if r["mean"] > 0 and r["p_holm"] < 0.05 else "not shown" for r in s3a}
    s3b = [compare(rows, "S3b", sc, cell, "ca3_v6", "ca3_v5") for sc, cell in sorted(att.items())]
    R["S3b"] = {r["setting"]: ("non-inferior" if r["lo"] > -MARGIN else "NOT non-inferior") + " to CA3-v5" for r in s3b}

    good = {"S2": sum(v.startswith("non-inferior") for v in R["S2"].values()), "S3a": sum(v.startswith("CA3") for v in R["S3a"].values()),
            "S3b": sum(v.startswith("non-inf") for v in R["S3b"].values())}
    runs = [r for cells in (clean, att) for x in cells.values() for m in x.values() for r in m.values()]
    L = ["# Study 2 (CA3-v6): verdicts against D30 (generated by scripts/verdicts_v6.py)", "",
         f"{len(runs)} runs; diverged: {sum(r['diverged'] for r in runs)}; devices: {dict(Counter(r['device'] for r in runs))}; "
         f"commits: {sorted({r['git_commit'] for r in runs})}", "",
         f"- S1: {R['S1']} (natural split, change per round, v6 - v5: " + (f"{txt(s1)}, n={s1['n']})" if s1 else f"v6 diverged for seeds {dead})")]
    for k, n in good.items():
        L.append(f"- {k}: {n} of {len(R[k])}")
    L += ["", "## S2 clean, v6 - FedAvg", ""]
    L += [f"- {r['setting']}: {R['S2'][r['setting']]} (macro-F1 {txt(r)}, p_holm {r['p_holm']:.3g}; benign FPR {txt(alarm[r['setting']])}; n={r['n']})" for r in fam]
    L += ["", "## S3a attacks, v6 - FedAvg", ""]
    L += [f"- {r['setting']}: {R['S3a'][r['setting']]} ({txt(r)}, p_holm {r['p_holm']:.3g}, n={r['n']})" for r in s3a]
    L += ["", "## S3b attacks, v6 - v5", ""] + [f"- {r['setting']}: {R['S3b'][r['setting']]} ({txt(r)}, n={r['n']})" for r in s3b]
    L += ["", "## Clean scores (descriptive)", ""] + table(rows, clean, "normclip")
    L += ["", "## Attack scores (descriptive)", ""] + table(rows, att, "multikrum")
    (ROOT / "results/tables/verdicts_v6.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(ROOT / "results/v6_stats.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(dict.fromkeys([*rows[0], "p_holm"]))); w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])
    print("\n".join(L))
    return R


if __name__ == "__main__":
    main()
