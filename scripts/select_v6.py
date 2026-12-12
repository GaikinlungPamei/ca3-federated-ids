"""CA3-v6 pilot: apply the stop rule (fixed before any run) to suite
v6_pilot. VALIDATION scores of tuning seeds 100-101 only; test scores are never read.

  swing = mean |change| of validation macro-F1 between successive rounds 11..20     level = mean of rounds 11..20
  A memory rho passes if, averaged over the two seeds,
    (a) natural split: swing <= 0.5 x CA3-v5's swing, and level > CA3-v5's level;
    (b) sign_flip and adaptive, each: level >= CA3-v5's level - 0.02.
  A v6 run that diverged fails its rho. Both pass -> higher natural level (tie -> rho 0.5). Neither -> STOP.

  python scripts/select_v6.py   -> results/tables/v6_pilot.md, and configs/ca3_v6_best.json if a rho passes
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.io import read_results  # noqa: E402

NAT, SIGN, ADAPT, LOW = "ton_iot|natural|clean", "ton_iot|a=0.5|sign_flip", "ton_iot|a=0.5|adaptive", "ton_iot|a=0.1|clean"
V6 = ("v6_r0.5", "v6_r0.25")                                 # order = tie-break order
CORE = ("ca3_v5",) + V6
GRID = {NAT: CORE + ("gamma0", "normclip", "fedavg_n"), SIGN: CORE, ADAPT: CORE, LOW: CORE}
SEEDS, ROUNDS, EPS = (100, 101), 20, 1e-9


def measure(r: dict):
    """Validation summary of one run, or None if it diverged (fewer than 20 scored rounds)."""
    v = [h["val_macro_f1"] for h in r["hist"] if "val_macro_f1" in h]
    if r["diverged"] or len(v) < ROUNDS:
        return None
    late = np.array(v[10:ROUNDS]); hs = r["hist"][10:ROUNDS]; big = int(np.argmax(r["n_i"]))
    return {"level": late.mean(), "swing": np.abs(np.diff(late)).mean(), "last": v[-1],
            "fpr": np.mean([h["val_benign_fpr"] for h in hs]), "w_big": np.mean([h["weights"][big] for h in hs]),
            "attackers": np.mean([h["attacker_mass"] for h in hs])}


def verdict(m: dict, var: str) -> dict:
    """Every criterion of the stop rule for one memory setting; m[(scenario, variant)] = mean summary or None."""
    if any(m[(sc, var)] is None for sc in (NAT, SIGN, ADAPT)):
        return {"no run diverged": False}
    n, n5 = m[(NAT, var)], m[(NAT, "ca3_v5")]
    out = {"natural swing at most half": n["swing"] <= 0.5 * n5["swing"] + EPS,
           "natural level higher": n["level"] > n5["level"] + EPS}
    for sc in (SIGN, ADAPT):
        out[f"{sc.split('|')[-1]} within 0.02"] = m[(sc, var)]["level"] >= m[(sc, "ca3_v5")]["level"] - 0.02 - EPS
    return {k: bool(v) for k, v in out.items()}


def main():
    rows = {}
    for r in read_results(ROOT / "results/fl_v6_pilot.jsonl"):
        sc, _, var = r["name"].rpartition("|"); rows[(sc, var, r["seed"])] = r
    want = [(sc, var, s) for sc, vs in GRID.items() for var in vs for s in SEEDS]
    missing = [k for k in want if k not in rows]
    if missing:
        raise SystemExit(f"v6_pilot incomplete: {len(missing)} of {len(want)} runs missing, e.g. {missing[:3]}; nothing written")
    per = {k: measure(rows[k]) for k in want}
    m = defaultdict(lambda: None)
    for sc, vs in GRID.items():
        for var in vs:
            two = [per[(sc, var, s)] for s in SEEDS]
            if all(two):
                m[(sc, var)] = {k: float(np.mean([x[k] for x in two])) for k in two[0]}
    bad = [sc for sc in (NAT, SIGN, ADAPT) if m[(sc, "ca3_v5")] is None]
    if bad:
        raise SystemExit(f"reference ca3_v5 diverged in {bad}: the stop rule cannot be applied; nothing written")

    L = ["# CA3-v6 pilot (validation, tuning seeds 100 and 101; rounds 11-20)", "",
         "Chooses the memory rho; proves nothing (two seeds). Test scores are not read.", "",
         "| Scenario | Variant | Mean macro-F1 | Seed 100 / 101 | Swing | Seed 100 / 101 | Round 20 | Benign FPR | Largest site's weight | Attackers' weight |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for sc, vs in GRID.items():
        for var in vs:
            x = m[(sc, var)]
            if x is None:
                L.append(f"| {sc} | {var} | diverged |  |  |  |  |  |  |  |"); continue
            pair = lambda k: " / ".join(f"{per[(sc, var, s)][k]:.3f}" for s in SEEDS)
            L.append(f"| {sc} | {var} | {x['level']:.3f} | {pair('level')} | {x['swing']:.3f} | {pair('swing')} | {x['last']:.3f} "
                     f"| {x['fpr']:.3f} | {x['w_big']:.3f} | {x['attackers']:.3f} |")
    V = {var: verdict(m, var) for var in V6}
    passed = [var for var in V6 if all(V[var].values())]
    L += ["", "## Stop rule", ""]
    for var in V6:
        L.append(f"- **{var}: {'PASS' if var in passed else 'FAIL'}** ("
                 + "; ".join(f"{k}: {'yes' if ok else 'NO'}" for k, ok in V[var].items()) + ")")
    if passed:
        best = max(passed, key=lambda var: m[(NAT, var)]["level"])     # max keeps the first on a tie -> rho 0.5
        hp = rows[(NAT, best, SEEDS[0])]["config"]["hp"]
        (ROOT / "configs/ca3_v6_best.json").write_text(json.dumps(hp, indent=1))
        L += ["", f"Selected: **{best}** {json.dumps(hp)}"]
    else:
        L += ["", "**STOP: neither rho passes. No final runs; the paper stays as it is and reports the failed try.**"]
    (ROOT / "results/tables/v6_pilot.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
