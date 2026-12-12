"""verdicts_v6.py: the Study 2 criteria (S1 stability, S2 clean, S3 attacks) on synthetic results of the full frozen grid."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.verdicts_v6 as V6  # noqa: E402
from scripts.run_fl import suites  # noqa: E402

NAT = "ton_iot|natural|gat_res"
JIT = [0.001, -0.002, 0.003, -0.001, 0.002, -0.003, 0.001, 0.002, -0.002, 0.0005]     # a little seed noise, so p-values exist
F1 = {"fedavg_n": 0.80, "normclip": 0.80, "multikrum": 0.80, "ca3_v5": 0.81, "ca3_v6": 0.82}
SWING = {"fedavg_n": 0.05, "normclip": 0.05, "multikrum": 0.05, "ca3_v5": 0.34, "ca3_v6": 0.10}


def curve(swing, last):
    """Wild first ten rounds (must be ignored); then successive rounds differ by exactly `swing`."""
    return [0.9 * (t % 2) for t in range(10)] + [0.6 + swing * (t % 2) for t in range(10, last)]


def build(tmp, f1=None, fpr=None, swing=None, diverged=(), drop=None, twice=None, rounds=None):
    """One record per job of the frozen suites. f1/fpr/swing override a value by (setting, method): number or seed -> number."""
    (tmp / "results/tables").mkdir(parents=True)
    val = lambda table, k, s, default: (lambda v: v(s) if callable(v) else v)((table or {}).get(k, default))
    for suite in ("v6_main", "v6_robust"):
        with open(tmp / f"results/fl_{suite}.jsonl", "w") as f:
            for j in suites(suite):
                (sc, _, meth), s = j["name"].rpartition("|"), j["seed"]; k, last = (sc, meth), j["cfg"]["rounds"]
                if (sc, meth, s) == drop:
                    continue
                noise = JIT[s - 500] * (1 + list(F1).index(meth)); dead = (sc, meth, s) in diverged
                rec = {"name": j["name"], "seed": s, "git_commit": "abc", "device": "cpu", "diverged": dead,
                       "config": {**j["cfg"], **({"rounds": rounds} if rounds else {})},
                       "test": None if dead else {"macro_f1": val(f1, k, s, F1[meth]) + noise, "benign_fpr": val(fpr, k, s, 0.01)},
                       "hist": [{"round": t + 1, "val_macro_f1": v} for t, v in enumerate(curve(val(swing, k, s, SWING[meth] + noise), last))]
                       if not dead else [{"round": 1, "diverged": True}]}
                f.write((json.dumps(rec) + "\n") * (2 if (sc, meth, s) == twice else 1))


def run(tmp, monkeypatch, **kw):
    build(tmp, **kw); monkeypatch.setattr(V6, "ROOT", tmp)
    return V6.main()


def test_everything_passes_on_a_good_grid(tmp_path, monkeypatch):
    R = run(tmp_path, monkeypatch, f1={(f"{d}|a=0.5|{a}", "fedavg_n"): 0.1 for d in ("ton_iot", "edge_iiotset") for a in ("sign_flip", "adaptive")})
    assert R["S1"] == "met"
    assert len(R["S2"]) == 5 and set(R["S2"].values()) == {"non-inferior and better"}
    assert set(R["S3a"]) == {f"{d}|a=0.5|{a}" for d in ("ton_iot", "edge_iiotset") for a in ("sign_flip", "adaptive")}
    assert set(R["S3a"].values()) == {"CA3-v6 > FedAvg"}
    assert len(R["S3b"]) == 10 and set(R["S3b"].values()) == {"non-inferior to CA3-v5"}
    md = (tmp_path / "results/tables/verdicts_v6.md").read_text(encoding="utf-8")
    assert "S2: 5 of 5" in md and "S3a: 4 of 4" in md and "S3b: 10 of 10" in md and (tmp_path / "results/v6_stats.csv").exists()


def test_s1_needs_the_interval_below_zero(tmp_path, monkeypatch):
    """v6 swings less on average, but not for every seed: the 95% CI of v6 - v5 contains 0 -> not met."""
    R = run(tmp_path, monkeypatch, swing={(NAT, "ca3_v6"): lambda s: 0.34 + (0.10 if s % 2 else -0.12)})
    assert R["S1"] == "not met"


def test_s1_reads_rounds_11_to_the_last_validation_round(tmp_path, monkeypatch):
    build(tmp_path); monkeypatch.setattr(V6, "ROOT", tmp_path)
    recs = [json.loads(x) for x in open(tmp_path / "results/fl_v6_main.jsonl")]
    for s in (500, 509):                                          # last round 20 and 19
        r = next(x for x in recs if x["name"] == NAT + "|ca3_v5" and x["seed"] == s)
        assert V6.swing(r) == pytest.approx(0.34 + JIT[s - 500] * 4)


def test_s1_fails_when_a_v6_run_diverged(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, diverged={(NAT, "ca3_v6", 503)})["S1"] == "not met"


@pytest.mark.parametrize("over, want", [
    ({"f1": {(NAT, "ca3_v6"): 0.75}}, "worse"),
    ({"f1": {(NAT, "ca3_v6"): lambda s: 0.80 + (0.08 if s % 2 else -0.08)}}, "inconclusive"),
    ({"f1": {(NAT, "ca3_v6"): lambda s: 0.80 + (0.004 if s % 2 else -0.004)}}, "non-inferior"),
    ({"fpr": {(NAT, "ca3_v6"): 0.05}}, "benign-FPR margin failed"),
    ({"diverged": {(NAT, "ca3_v6", s) for s in range(500, 510)}}, "worse"),             # a diverged run counts as 0
])
def test_s2_wording(tmp_path, monkeypatch, over, want):
    R = run(tmp_path, monkeypatch, **over)
    assert R["S2"][NAT] == want
    assert [v for k, v in R["S2"].items() if k != NAT] == ["non-inferior and better"] * 4
    good = 5 if want.startswith("non-inferior") else 4
    assert f"S2: {good} of 5" in (tmp_path / "results/tables/verdicts_v6.md").read_text(encoding="utf-8")


def test_s2_better_needs_holm_over_the_five_settings(tmp_path, monkeypatch):
    """p about 0.02 in one setting and 0.5 or more in the other four: Holm gives 0.1, so 'better' is not claimed."""
    flat = {(sc, "ca3_v6"): lambda s: 0.80 - 2 * JIT[s - 500] for sc in {j["name"].rpartition("|")[0] for j in suites("v6_main")}}
    R = run(tmp_path, monkeypatch, f1={**flat, (NAT, "ca3_v6"): lambda s: 0.80 + (0.012 if s % 2 else -0.0005) - 4 * JIT[s - 500]})
    assert R["S2"][NAT] == "non-inferior"


def test_s3a_not_shown_and_s3b_not_kept(tmp_path, monkeypatch):
    T = "ton_iot|a=0.5|sign_flip"
    R = run(tmp_path, monkeypatch, f1={(T, "ca3_v6"): 0.76})
    assert R["S3a"][T] == "not shown" and R["S3b"][T] == "NOT non-inferior to CA3-v5"
    assert sum(v == "non-inferior to CA3-v5" for v in R["S3b"].values()) == 9


def test_s3b_margin_is_two_hundredths(tmp_path, monkeypatch):
    T, U = "edge_iiotset|a=0.5|lie_n", "edge_iiotset|a=0.5|scale"
    same = lambda d: (lambda s: 0.81 - d - JIT[s - 500])          # v5 noise is 4x, v6 noise 5x JIT: the difference is exactly -d
    R = run(tmp_path, monkeypatch, f1={(T, "ca3_v6"): same(0.019), (U, "ca3_v6"): same(0.021)})
    assert R["S3b"][T] == "non-inferior to CA3-v5" and R["S3b"][U] == "NOT non-inferior to CA3-v5"


@pytest.mark.parametrize("bad", [{"drop": (NAT, "ca3_v6", 504)}, {"twice": (NAT, "ca3_v6", 504)}, {"rounds": 20}])
def test_wrong_grid_is_refused_and_nothing_is_written(tmp_path, monkeypatch, bad):
    with pytest.raises(SystemExit, match="nothing written"):
        run(tmp_path, monkeypatch, **bad)
    assert not list((tmp_path / "results/tables").iterdir()) and not (tmp_path / "results/v6_stats.csv").exists()


def test_halves_are_shown_apart(tmp_path, monkeypatch):
    """Last round 20 (seeds 500-504) and 19 (505-509) of the natural split, v6 - FedAvg, in the table."""
    run(tmp_path, monkeypatch, f1={(NAT, "ca3_v6"): lambda s: (0.90 if s < 505 else 0.70) - 5 * JIT[s - 500],
                                   (NAT, "fedavg_n"): lambda s: 0.80 - JIT[s - 500]})
    md = (tmp_path / "results/tables/verdicts_v6.md").read_text(encoding="utf-8")
    line = next(x for x in md.splitlines() if x.startswith(f"| {NAT.replace('|', ' ')} |"))
    assert "+0.100 / -0.100" in line


def test_s3b_needs_the_whole_interval_above_the_margin(tmp_path, monkeypatch):
    """Same mean as v5 but very noisy: the interval reaches below -0.02, so non-inferiority is not shown."""
    T = "ton_iot|a=0.5|lie_n"
    R = run(tmp_path, monkeypatch, f1={(T, "ca3_v6"): lambda s: 0.81 + (0.08 if s % 2 else -0.08)})
    assert R["S3b"][T] == "NOT non-inferior to CA3-v5"
