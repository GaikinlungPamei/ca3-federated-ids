"""Study 2 (CA3-v6) for the journal paper: read-only, every value comes from results/.

  registered criteria  results/v6_stats.csv, written by scripts/verdicts_v6.py (S1, S2, S3a, S3b, fixed before the final runs)
  run records          results/fl_v6_main.jsonl (clean, seeds 500-509) and results/fl_v6_robust.jsonl (attacks, seeds 500-505),
                       loaded through verdicts_v6.load, which refuses an incomplete, repeated or altered grid
  pilot                results/fl_v6_pilot.jsonl (validation, tuning seeds 100-101), summarised with select_v6.measure
Descriptive and not registered (labelled so in the paper): parity means, the largest site's weight, validation averages, the
two halves of the seeds, and the expected interval widths taken from Study 1.
Used by make_study2.py.
"""
import csv
import json
from collections import defaultdict

import numpy as np

import analysis as A                                   # puts the repository on sys.path
import scripts.select_v6 as P                          # noqa: E402
import scripts.verdicts_v6 as V                        # noqa: E402
from src.common.io import read_results                 # noqa: E402

CLEAN, ATK, ATTACK, CLEAN_LABEL = A.CLEAN, A.ATK, A.ATTACK, A.CLEAN_LABEL
LABEL = {**A.LABEL, "ca3_v6": "CA3-v6"}
RULES = {"v6_main": ["fedavg_n", "normclip", "ca3_v5", "ca3_v6"], "v6_robust": ["fedavg_n", "multikrum", "ca3_v5", "ca3_v6"]}
TESTED = ("sign_flip", "adaptive")                     # the attacks of criterion S3a
FLOAT = ("mean", "lo", "hi", "p_t", "p_wilcoxon", "p_holm")
_cache = {}


def suite_of(setting: str) -> str:
    return "v6_main" if setting in CLEAN.values() else "v6_robust"


def cells(suite: str) -> dict:
    if suite not in _cache:
        _cache[suite] = V.load(suite)
    return _cache[suite]


def runs(setting: str, method: str) -> list:
    """Run records of one setting and rule, in ascending seed order (the same order for every rule)."""
    d = cells(suite_of(setting))[setting][method]
    return [d[s] for s in sorted(d)]


def values(setting: str, method: str, metric: str = "macro_f1") -> np.ndarray:
    return np.array([V.f1(r) if metric == "macro_f1" else V.fpr(r) for r in runs(setting, method)])


def stats_rows() -> list:
    if "rows" not in _cache:
        with open(A.REPO / "results/v6_stats.csv", encoding="utf-8") as f:
            _cache["rows"] = list(csv.DictReader(f))
    return _cache["rows"]


def stat(test: str, setting: str, reference: str, measure: str = "f1", method: str = "ca3_v6") -> dict:
    """One row of v6_stats.csv: method - reference, paired by seed (mean, lo, hi of the 95% t interval, wins, losses, p)."""
    hit = [r for r in stats_rows() if (r["test"], r["setting"], r["method"], r["reference"], r["measure"]) ==
           (test, setting, method, reference, measure)]
    assert len(hit) == 1, (test, setting, method, reference, measure, len(hit))
    return {k: (float(v) if k in FLOAT and v != "" else v) for k, v in hit[0].items()}


def s2_reading(setting: str) -> str:
    """Criterion S2 in words, with the verdict script's own rule."""
    return V.s2_word(stat("S2", setting, "fedavg_n"), stat("S2", setting, "fedavg_n", "fpr"))


def swing(setting: str, method: str) -> float:
    """Mean over seeds of the S1 swing: mean |change| of validation macro-F1 between successive rounds, 11 to the last."""
    return float(np.mean([V.swing(r) for r in runs(setting, method)]))


def curves(setting: str, method: str, upto: int = 19) -> np.ndarray:
    """Validation macro-F1 by (seed, round) for rounds 1..upto; every run has at least 19 rounds."""
    return np.array([[h["val_macro_f1"] for h in r["hist"][:upto]] for r in runs(setting, method)])


def big_curves(setting: str, method: str, upto: int = 19) -> np.ndarray:
    """Aggregation weight of the site with the most training records, by (seed, round)."""
    return np.array([[h["weights"][int(np.argmax(r["n_i"]))] for h in r["hist"][:upto]] for r in runs(setting, method)])


def big_weight(setting: str, method: str) -> tuple:
    """Largest site, rounds 11 to the last: mean weight, and mean |change| of the weight between successive rounds."""
    lv, ch = [], []
    for r in runs(setting, method):
        w = np.array([h["weights"][int(np.argmax(r["n_i"]))] for h in r["hist"][10:]])
        lv.append(w.mean()); ch.append(np.abs(np.diff(w)).mean())
    return float(np.mean(lv)), float(np.mean(ch))


def parity(setting: str, method: str, first: int = 5, last: int = 19) -> dict:
    """Mean validation macro-F1 after even and after odd rounds, rounds first..last (every run has round 19)."""
    out = {"even": [], "odd": []}
    for r in runs(setting, method):
        for h in r["hist"][first - 1:last]:
            out["even" if h["round"] % 2 == 0 else "odd"].append(h["val_macro_f1"])
    return {k: float(np.mean(v)) for k, v in out.items()}


def halves(setting: str, method: str, ref: str = "fedavg_n") -> dict:
    """Test macro-F1 of method - ref, paired, apart for the seeds that stop after round 20 and after round 19."""
    a, b = runs(setting, method), runs(setting, ref)
    assert [x["seed"] for x in a] == [y["seed"] for y in b]
    out = {}
    for last in (20, 19):
        d = np.array([V.f1(x) - V.f1(y) for x, y in zip(a, b) if x["config"]["rounds"] == last])
        out[last] = A.paired(d) + (len(d),)
    return out


def val_avg(setting: str, method: str, ref: str = "fedavg_n", first: int = 11, last: int = 19) -> tuple:
    """Validation macro-F1 of method - ref averaged over rounds first..last, paired by seed: mean, lo, hi."""
    return A.paired(curves(setting, method)[:, first - 1:last].mean(1) - curves(setting, ref)[:, first - 1:last].mean(1))


def pilot() -> dict:
    """Pilot (tuning seeds 100 and 101, validation, rounds 11-20): mean over the two seeds of select_v6.measure."""
    acc = defaultdict(list)
    for r in read_results(A.REPO / "results/fl_v6_pilot.jsonl"):
        sc, _, var = r["name"].rpartition("|"); acc[(sc, var)].append(P.measure(r))
    assert all(len(v) == 2 and all(v) for v in acc.values()), {k: len(v) for k, v in acc.items()}
    return {k: {q: float(np.mean([x[q] for x in v])) for q in ("level", "swing")} for k, v in acc.items()}


def study1_halfwidth(setting: str) -> float:
    """Half-width of the 95% interval of CA3-v5 - FedAvg in Study 1: the width Study 2 could expect."""
    r = A.stat(setting, "ca3_v5", "fedavg_n", rq="RQ2")
    return (float(r["ci_hi"]) - float(r["ci_lo"])) / 2


def rho() -> float:
    return float(json.loads((A.REPO / "configs/ca3_v6_best.json").read_text())["mem_rho"])


def devices() -> dict:
    """Devices per suite, and a check that every federation (setting and seed) of a suite ran on one device."""
    out = {}
    for suite in ("v6_main", "v6_robust"):
        fed = defaultdict(set); n = defaultdict(int)
        for st, c in cells(suite).items():
            for d in c.values():
                for s, r in d.items():
                    fed[(st, s)].add(r["device"]); n[r["device"]] += 1
        assert all(len(x) == 1 for x in fed.values()), suite
        out[suite] = dict(n)
    return out
