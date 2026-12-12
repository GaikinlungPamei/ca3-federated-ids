"""Read-only analysis of the final runs for the journal paper. Every value comes from results/; nothing is typed in.

Used by make_numbers.py (macros), make_tables.py (tables) and make_figures.py (figures).
  stats rows      results/v5_stats.csv, written by scripts/verdicts.py (pre-registered tests)
  run metrics     results/fl_v5_main.jsonl (clean, seeds 400-409) and results/fl_v5_robust.jsonl (attacks, seeds 400-405)
  mechanism       logged per-round fields (weights, upd_norms, cos_med) and reported sizes
Post hoc (not pre-registered, labelled as such in the paper): the weight decomposition and the round-to-round stability check.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
REPO = HERE.parent                                   # the repository root (this folder is <repo>/paper)
sys.path.insert(0, str(REPO))
import scripts.verdicts as verdicts  # noqa: E402
from scripts.v5_diagnostics import run_summary  # noqa: E402
from src.common.io import read_results  # noqa: E402
from src.fl.aggregators import cap_and_renorm, size_slope, softmax, zscore  # noqa: E402

RULES = ["fedavg_n", "fedprox", "normclip", "median", "trimmed", "multikrum", "ca3_v4", "ca3_v5"]
LABEL = {"fedavg_n": "FedAvg", "fedprox": "FedProx", "normclip": "Norm bounding", "median": "Median", "trimmed": "Trimmed mean",
         "multikrum": "Multi-Krum", "ca3_v4": "CA3-v4", "ca3_v5": "CA3-v5"}
CLEAN = {"T01": "ton_iot|a=0.1|gat_res", "T05": "ton_iot|a=0.5|gat_res", "TN": "ton_iot|natural|gat_res",
         "E01": "edge_iiotset|a=0.1|gat_res", "E05": "edge_iiotset|a=0.5|gat_res"}
CLEAN_LABEL = {"T01": r"TON\_IoT, $\alpha=0.1$", "T05": r"TON\_IoT, $\alpha=0.5$", "TN": r"TON\_IoT, natural",
               "E01": r"Edge-IIoTset, $\alpha=0.1$", "E05": r"Edge-IIoTset, $\alpha=0.5$"}
ATTACK = {"scale": "Scale", "sign_flip": "Sign flip", "adaptive": "Adaptive", "labelflip": "Label flip", "lie_n": "Size lie"}
ATK = {f"{d}.{a}": f"{ds}|a=0.5|{a}" for d, ds in (("T", "ton_iot"), ("E", "edge_iiotset")) for a in ATTACK}
ROBUST = ["median", "trimmed", "multikrum", "normclip"]          # P4 baselines

_cache = {}


def stats_rows():
    if "stats" not in _cache:
        with open(REPO / "results/v5_stats.csv", encoding="utf-8") as f:
            _cache["stats"] = list(csv.DictReader(f))
    return _cache["stats"]


def stat(setting, method, reference, metric="macro_f1", rq=None):
    hits = [r for r in stats_rows() if (r["setting"], r["method"], r["reference"], r["metric"]) == (setting, method, reference, metric)
            and (rq is None or r["rq"] == rq)]
    assert len(hits) == 1, (setting, method, reference, metric, rq, len(hits))
    return hits[0]


def cells(suite):
    if suite not in _cache:
        _cache[suite] = {s: {m: dict(d) for m, d in c.items()} for s, c in verdicts.load(suite).items()}
    return _cache[suite]


def values(setting, method, metric="macro_f1"):
    suite = "v5_main" if setting in CLEAN.values() else "v5_robust"
    d = cells(suite)[setting][method]
    return np.array([verdicts.metric(d[s], metric) for s in sorted(d)])


def best_robust(setting):
    return max(ROBUST, key=lambda m: values(setting, m).mean())


def gap_to_best(setting):
    """P4 in any setting, with the same paired test the verdict script uses."""
    suite = "v5_main" if setting in CLEAN.values() else "v5_robust"
    b = best_robust(setting)
    return b, verdicts.compare("P4", suite, setting, cells(suite)[setting], "ca3_v5", b, "macro_f1")


def records(suite):
    key = "rec_" + suite
    if key not in _cache:
        _cache[key] = list(read_results(REPO / f"results/fl_{suite}.jsonl"))
    return _cache[key]


# ---------------------------------------------------------------- mechanism (criterion M) and weight decomposition
HP = dict(beta=1.0, gamma=0.5, tau=2.0, w_max=0.3)               # frozen values of CA3-v4 and CA3-v5


def _z(V):
    mad = 1.4826 * np.median(np.abs(V - np.median(V))) + 1e-6
    return np.clip((V - np.median(V)) / mad, 0.0, 10.0)


def _weights(n, z):
    Q = np.log1p(n) / np.log1p(n).max()
    return cap_and_renorm(softmax((HP["beta"] * zscore(Q) - HP["gamma"] * z) / HP["tau"]), HP["w_max"])


def _parts(n, L, c, rule):
    n = np.maximum(n, 1.0)
    b = size_slope(n, L) if rule == "ca3_v5" else 0.0
    expected = np.median(L) if b == 0 else np.median(L / n ** b) * n ** b
    return 1.0 - c, np.abs(np.log(L / expected))


def mechanism():
    """Per setting and rule: means over seeds of the run summaries, attacker weight, and for CA3 rules the weight the largest
    honest site would get (i) with no divergence penalty and (ii) with the direction part alone, recomputed from the logs."""
    if "mech" in _cache:
        return _cache["mech"]
    out, err, cap = {}, 0.0, defaultdict(int)
    rounds, krum = defaultdict(int), defaultdict(int)
    for suite in ("v5_main", "v5_robust"):
        acc = defaultdict(lambda: defaultdict(list))
        for r in records(suite):
            s, _, m = r["name"].rpartition("|")
            q = run_summary(r); a = acc[(s, m)]
            for k in ("largest_weight", "fedavg_share", "slope_median", "slope_min", "slope_max", "corr_logn_lognorm_honest",
                      "v4_resid_honest", "v5_resid_honest", "v4_resid_malicious", "v5_resid_malicious", "cos_honest", "cos_malicious"):
                if q[k] is not None:
                    a[k].append(q[k])
            hon = [k for k in range(len(r["n_i"])) if k not in set(r["malicious"] or [])]; ln = np.log(np.array(r["n_i"], float)[hon])
            a["corr_round"].append(np.mean([np.corrcoef(ln, np.log(np.array(h["upd_norms"])[hon] + 1e-12))[0, 1] for h in r["hist"]]))
            a["mass"].append(np.mean([h["attacker_mass"] for h in r["hist"]]))
            big = q["largest_honest_site"]; n = np.array(r["n_reported"], float)
            if m == "multikrum":
                krum[s] += sum(h["weights"][big] > 0 for h in r["hist"]); rounds[s] += len(r["hist"])
            if m in ("ca3_v4", "ca3_v5"):
                w0, wd, zz = [], [], []
                for h in r["hist"]:
                    w = np.array(h["weights"]); L = np.array(h["upd_norms"]) + 1e-12; c = np.array(h["cos_med"])
                    d, l = _parts(n, L, c, m)
                    err = max(err, float(np.abs(_weights(n, _z(d + l)) - w).max()))
                    cap[(suite, m)] += int(w.max() >= 0.2999); cap[(suite, m, "rounds")] += 1
                    w0.append(_weights(n, np.zeros_like(n))[big]); wd.append(_weights(n, _z(d))[big]); zz.append(_z(d + l)[big])
                a["w_nodiv"].append(np.mean(w0)); a["w_dir"].append(np.mean(wd)); a["z_big"].append(np.mean(zz))
        for k, a in acc.items():
            out[k] = {f: (float(np.mean(x)), float(np.min(x)), float(np.max(x))) for f, x in a.items()}
    assert err < 1e-3, err                                        # the logged weights are reproduced from the logged fields
    _cache["mech"] = (out, {"err": err, "cap": dict(cap), "krum": dict(krum), "rounds": dict(rounds)})
    return _cache["mech"]


# ---------------------------------------------------------------- post hoc: does the last round represent the run?
REF = {"fedavg_n": "FedAvg", "ca3_v4": "CA3-v4", "normclip": "Norm bounding"}


def curves(setting, method, field="val_macro_f1"):
    """Validation values by (seed, round); seeds in ascending order."""
    suite = "v5_main" if setting in CLEAN.values() else "v5_robust"
    q = sorted((r for r in records(suite) if r["name"] == f"{setting}|{method}"), key=lambda r: r["seed"])
    return np.array([[h[field] for h in r["hist"]] for r in q])


def paired(d):
    h = student.ppf(0.975, len(d) - 1) * d.std(ddof=1) / len(d) ** 0.5
    return float(d.mean()), float(d.mean() - h), float(d.mean() + h)


def stability(setting, ref="fedavg_n", method="ca3_v5"):
    """Paired difference of validation macro-F1 (mean, CI) at the last round, at the round before it and over rounds 11-20."""
    D = curves(setting, method) - curves(setting, ref)
    return {"r20": paired(D[:, 19]), "r19": paired(D[:, 18]), "avg": paired(D[:, 10:].mean(1))}


def swing(setting, method):
    """Mean absolute change of validation macro-F1 between successive rounds, rounds 5-20."""
    return float(np.abs(np.diff(curves(setting, method)[:, 4:], axis=1)).mean())


def phases():
    """CA3-v5 on the natural split, rounds 5-20: means over odd and over even rounds of logged fields of the largest site."""
    s = CLEAN["TN"]; out = defaultdict(lambda: defaultdict(list))
    for r in records("v5_main"):
        if r["name"] != f"{s}|ca3_v5":
            continue
        n = np.array(r["n_reported"], float); big = int(np.argmax(r["n_i"]))
        for h in r["hist"][4:]:
            L = np.array(h["upd_norms"]) + 1e-12; d, l = _parts(n, L, np.array(h["cos_med"]), "ca3_v5")
            o = out["even" if h["round"] % 2 == 0 else "odd"]
            for k, x in (("w", h["weights"][big]), ("dir", d[big]), ("len", l[big]), ("z", _z(d + l)[big]), ("f1", h["val_macro_f1"]), ("fpr", h["val_benign_fpr"])):
                o[k].append(x)
    return {p: {k: float(np.mean(x)) for k, x in o.items()} for p, o in out.items()}


def attacker_shares():
    """Per attack dataset: {seed: (true data share of the two malicious sites, FedAvg macro-F1 under scaling)}."""
    out = defaultdict(dict)
    for r in records("v5_robust"):
        s, _, m = r["name"].rpartition("|")
        if m == "fedavg_n" and s.endswith("|scale"):
            n = np.array(r["n_i"], float)
            out["T" if s.startswith("ton") else "E"][r["seed"]] = (float(n[r["malicious"]].sum() / n.sum()),
                                                                   verdicts.metric(r["test"], "macro_f1"))
    return out


if __name__ == "__main__":
    print({k: stability(s) for k, s in CLEAN.items()}); print(phases())
    _, d = mechanism(); print(d)
    print({k: dict(sorted(v.items())) for k, v in attacker_shares().items()})
    for k, s in CLEAN.items():
        b, g = gap_to_best(s); print(k, b, {x: round(g[x], 4) for x in ("mean_diff", "ci_lo", "ci_hi")}, g["wins"], g["losses"])
