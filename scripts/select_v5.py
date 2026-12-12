"""Pick CA3-v5's divergence strength gamma from the TUNING suite v5_tune only (validation macro-F1, tuning seeds
100-101). Criterion = mean final-round VALIDATION macro-F1 over the five scenarios x two seeds (the CA3-v4 rule of s33_tune plus
the adaptive attack); a tie goes to the smaller gamma. Test metrics are never read. A gamma with an incomplete grid
stops the script before anything is written. The Phase-I selection script is NOT reused: it rewrites ca3_v4_best.json.

  python scripts/select_v5.py            -> configs/ca3_v5_best.json + a printed ranking
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.io import read_results  # noqa: E402

GAMMAS = (0.5, 1.0, 2.0)
EXPECTED = 10                                    # 5 scenarios x 2 tuning seeds per gamma


def val_f1(r) -> float:
    return r["val"]["macro_f1"] if r.get("val") else 0.0      # a diverged run counts as 0


def reference_means() -> dict:
    """For context only: FedAvg and CA3-v4 (gamma 0.5) per scenario from s33_tune (+ the v5_tune adaptive refs)."""
    out = defaultdict(list)
    for f in ("results/fl_s33_tune.jsonl", "results/fl_v5_tune.jsonl"):
        for r in read_results(ROOT / f):
            parts = r["name"].split("|"); meth = parts[-1]; scen = "|".join(parts[1:3])
            if meth == "fedavg_n" or (meth == "ca3_v4" and parts[3] == "gamma=0.5"):
                out[(meth, scen)].append(val_f1(r))
    return {k: float(np.mean(v)) for k, v in out.items()}


def main():
    rows = [r for r in read_results(ROOT / "results/fl_v5_tune.jsonl") if r["name"].endswith("|ca3_v5")]
    by, per, hp_of = defaultdict(list), defaultdict(lambda: defaultdict(list)), {}
    for r in rows:
        parts = r["name"].split("|"); scen = "|".join(parts[1:3]); g = float(parts[3].split("=")[1])
        by[g].append(val_f1(r)); per[g][scen].append(val_f1(r)); hp_of[g] = r["config"]["hp"]
    missing = {g: len(by.get(g, [])) for g in GAMMAS if len(by.get(g, [])) != EXPECTED}
    if missing:
        raise SystemExit(f"v5_tune incomplete (runs per gamma, need {EXPECTED}): {missing}; nothing written")
    scen_names = sorted({s for d in per.values() for s in d})
    print(f"{'gamma':>6s} {'mean':>7s}  " + "  ".join(f"{s:>16s}" for s in scen_names))
    for g in sorted(GAMMAS, key=lambda g: (-np.mean(by[g]), g)):
        print(f"{g:6.1f} {np.mean(by[g]):7.4f}  " + "  ".join(f"{np.mean(per[g][s]):16.4f}" for s in scen_names))
    for (meth, scen), v in sorted(reference_means().items()):
        print(f"  reference {meth:8s} {scen:16s} {v:.4f}")
    best = max(GAMMAS, key=lambda g: (np.mean(by[g]), -g))      # highest mean; tie -> smaller gamma
    hp = {k: v for k, v in hp_of[best].items()}
    (ROOT / "configs" / "ca3_v5_best.json").write_text(json.dumps(hp, indent=1))
    print("SELECTED:", json.dumps({"ca3_v5": hp, "mean_val_macro_f1": round(float(np.mean(by[best])), 4)}))


if __name__ == "__main__":
    main()
