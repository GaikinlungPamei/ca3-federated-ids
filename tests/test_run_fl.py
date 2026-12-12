"""Runner guards: the s53_scaling suite copies the frozen protocol.json hyperparameters, and a suite owned by the other
machine is refused (prevents two machines appending to one results file)."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.run_fl as rf  # noqa: E402


def test_s53_scaling_uses_frozen_hyperparameters():
    P = json.loads((ROOT / "configs/final/protocol.json").read_text())
    jobs = rf.suites("s53_scaling")
    assert len(jobs) == 3 * 3 * 4 and {j["seed"] for j in jobs} == set(P["seeds"][:3])
    for j in jobs:
        c, meth = j["cfg"], j["name"].split("|")[-1]
        for k, v in P["methods"][meth].items():
            assert c[k] == v                                    # hp / mu / method copied, never tuned here
        assert c["model"] == P["model"] and c["rounds"] == P["rounds"]
        assert ("min_client_rows" in c) == (c["n_clients"] == 50)


def test_suite_owned_by_other_machine_is_refused(monkeypatch):
    here = "colab" if rf.on_colab() else "laptop"
    other = next(s for s, o in rf.OWNERS.items() if o != here)
    monkeypatch.setattr(sys, "argv", ["run_fl.py", "--suite", other, "--budget", "0"])
    with pytest.raises(SystemExit, match="nothing was run here"):
        rf.main()


def test_plan_bundles_reverse_starts_from_the_last_federation():
    """Hand-over: the second machine (laptop, --reverse) starts from the LAST federation while Colab starts from
    the first, so the two never start the same federation; each federation keeps its 8 methods together."""
    jobs = rf.suites("v5_main")
    fwd, rev = rf.plan_bundles(jobs, reverse=False), rf.plan_bundles(jobs, reverse=True)
    assert len(fwd) == len(rev) == 5 * 10                       # 5 clean settings x 10 seeds
    assert all(len(b) == 8 for b in fwd)                        # one federation = the 8 methods of (setting, seed)
    assert all(len({rf.fed_key(j) for j in b}) == 1 for b in fwd)
    assert rev == fwd[::-1]
    assert fwd[0][0]["seed"] == 400 and rev[0][0]["seed"] == 409
    assert [j["name"] for j in rev[0]] == [j["name"] for j in fwd[-1]]   # job order inside a federation unchanged


D5 = dict(alpha=0.0, beta=1.0, gamma=0.5, tau=2.0, w_max=0.3)


def test_v5_tune_uses_tuning_seeds_only():
    """Phase II: gamma tuned on VALIDATION with tuning seeds only, s33_tune setup, CA3-v4 values otherwise."""
    jobs = rf.suites("v5_tune")
    assert len(jobs) == 34 and {j["seed"] for j in jobs} <= {100, 101}
    for j in jobs:
        c = j["cfg"]
        assert c["train_subsample"] == 50_000 and c["rounds"] == 15 and c["dataset"] == "ton_iot"
        if c["method"] == "ca3_v5":
            assert {k: v for k, v in c["hp"].items() if k != "gamma"} == {k: v for k, v in D5.items() if k != "gamma"}
            assert c["hp"]["gamma"] in (0.5, 1.0, 2.0)
    refs = [j for j in jobs if j["cfg"]["method"] != "ca3_v5"]
    assert len(refs) == 4 and all(j["cfg"]["attack"] == "adaptive" for j in refs)
    assert sum(j["cfg"]["method"] == "ca3_v5" and j["cfg"].get("attack") == "adaptive" for j in jobs) == 6


def test_v5_diag_jobs():
    P = json.loads((ROOT / "configs/final/protocol.json").read_text())
    jobs = rf.suites("v5_diag")
    assert len(jobs) == 12 and {j["seed"] for j in jobs} <= {100, 101}
    for j in jobs:
        c = j["cfg"]
        assert c["method"] in ("ca3_v4", "ca3_v5") and c["hp"] == P["methods"]["ca3_v4"]["hp"]
        assert c.get("train_subsample") is None and c["rounds"] == 20 and c["model"] == "gat_res"


def test_v5_suites_have_owners():
    assert rf.OWNERS["v5_diag"] == rf.OWNERS["v5_tune"] == rf.OWNERS["v5_robust"] == "laptop"
    assert rf.OWNERS["v5_main"] == "colab"


def test_git_commit_marks_uncommitted_code(monkeypatch):
    """Run records must not claim a commit that lacks the code that produced them: uncommitted changes in src/,
    scripts/ or configs/ add '-dirty'. Result files (results/) are appended during runs and do not count."""
    calls = []

    def fake(cmd, text=True):
        calls.append(cmd)
        return "abc1234\n" if "rev-parse" in cmd else fake.status
    monkeypatch.setattr(rf.subprocess, "check_output", fake)
    fake.status = ""
    assert rf.git_commit() == "abc1234"
    fake.status = " M src/fl/aggregators.py\n"
    assert rf.git_commit() == "abc1234-dirty"
    assert any(c[-3:] == ["src", "scripts", "configs"] for c in calls)


def test_v5_final_suites_from_frozen_protocol():
    """v5_main / v5_robust copy configs/final/protocol_v5.json exactly; fresh seeds only (clean 400-409, ten seeds chosen
    on 2026-12-05; attacks 400-405); CA3-v5 values are the validation-selected ones
    (configs/ca3_v5_best.json); CA3-v4 keeps its Phase-I values; settings = Phase-I settings."""
    P = json.loads((ROOT / "configs/final/protocol_v5.json").read_text())
    P1 = json.loads((ROOT / "configs/final/protocol.json").read_text())
    assert P["main_seeds"] == list(range(400, 410)) and P["robust_seeds"] == list(range(400, 406))
    assert "seeds" not in P                                  # one meaning per key: no ambiguous shared seed list
    assert P["methods"]["ca3_v5"]["hp"] == json.loads((ROOT / "configs/ca3_v5_best.json").read_text())
    assert P["methods"]["ca3_v4"] == P1["methods"]["ca3_v4"] and P["main_settings"] == P1["main_settings"]
    assert P["attacks"] == ["scale", "sign_flip", "labelflip", "lie_n", "adaptive"]
    assert set(P["methods"]) == {"fedavg_n", "fedprox", "normclip", "median", "trimmed", "multikrum", "ca3_v4", "ca3_v5"}
    main, rob = rf.suites("v5_main"), rf.suites("v5_robust")
    assert len(main) == 400 and len(rob) == 480
    assert {j["seed"] for j in main} == set(P["main_seeds"]) and {j["seed"] for j in rob} == set(P["robust_seeds"])
    for j in main + rob:
        assert not (100 <= j["seed"] <= 101 or 300 <= j["seed"] <= 309)   # tuning and Phase-I seeds never reused
        meth = j["name"].split("|")[-1]
        for k, v in P["methods"][meth].items():
            assert j["cfg"][k] == v
        assert j["cfg"]["model"] == P["model"] and j["cfg"]["rounds"] == P["rounds"] and j["cfg"]["n_clients"] == 10
    assert all(j["cfg"]["attack_frac"] == P["attack_frac"] and j["cfg"]["attack"] in P["attacks"] for j in rob)


def test_v6_pilot_jobs():
    """CA3-v6 pilot (plan 2026-12-08): 30 runs, tuning seeds only, full data, 20 rounds, settings of protocol_v5."""
    from collections import Counter
    P = json.loads((ROOT / "configs/final/protocol_v5.json").read_text())
    v5 = P["methods"]["ca3_v5"]["hp"]
    jobs = rf.suites("v6_pilot")
    assert len(jobs) == 30 and {j["seed"] for j in jobs} == {100, 101}
    assert len({(j["name"], j["seed"]) for j in jobs}) == 30 and rf.OWNERS["v6_pilot"] == "laptop"
    per = Counter(j["name"].rpartition("|")[0] for j in jobs)
    assert per == {"ton_iot|natural|clean": 12, "ton_iot|a=0.5|sign_flip": 6, "ton_iot|a=0.5|adaptive": 6,
                   "ton_iot|a=0.1|clean": 6}
    for j in jobs:
        c, var = j["cfg"], j["name"].rpartition("|")[2]
        assert c["dataset"] == "ton_iot" and c["model"] == "gat_res" and c["rounds"] == 20 and c["n_clients"] == 10
        assert "train_subsample" not in c
        if var.startswith("v6_r"):
            assert c["method"] == "ca3_v6" and c["hp"] == {**v5, "mem_rho": float(var[4:])}
        elif var == "gamma0":
            assert c["method"] == "ca3_v5" and c["hp"] == {**v5, "gamma": 0.0}
        elif var == "ca3_v5":
            assert c["method"] == "ca3_v5" and c["hp"] == v5
        else:
            assert var == c["method"] and var in ("fedavg_n", "normclip")
        if "attack" in c:
            assert c["attack_frac"] == P["attack_frac"] and c["attack"] in j["name"]
    assert {j["name"].rpartition("|")[2] for j in jobs} == {"ca3_v5", "gamma0", "v6_r0.5", "v6_r0.25", "normclip", "fedavg_n"}
    assert all(len({rf.fed_key(j) for j in b}) == 1 for b in rf.plan_bundles(jobs)) and len(rf.plan_bundles(jobs)) == 8


def test_v6_final_suites_from_frozen_protocol():
    """v6_main / v6_robust copy configs/final/protocol_v6.json exactly. Fresh seeds; half of them stop after round 20 and
    half after round 19 (a two-round swing cannot decide the result); CA3-v6 = CA3-v5's values plus the pilot's memory."""
    from collections import Counter
    P = json.loads((ROOT / "configs/final/protocol_v6.json").read_text())
    P5 = json.loads((ROOT / "configs/final/protocol_v5.json").read_text())
    v5 = P5["methods"]["ca3_v5"]["hp"]
    assert P["main_methods"]["ca3_v6"]["hp"] == json.loads((ROOT / "configs/ca3_v6_best.json").read_text()) == {**v5, "mem_rho": 0.5}
    assert list(P["main_methods"]) == ["fedavg_n", "normclip", "ca3_v5", "ca3_v6"]
    assert list(P["robust_methods"]) == ["fedavg_n", "multikrum", "ca3_v5", "ca3_v6"]
    for k in ("main_settings", "robust_settings", "attacks", "attack_frac", "model", "n_clients"):
        assert P[k] == P5[k]                                      # only the rules and the seeds differ from Study 1
    main, rob = rf.suites("v6_main"), rf.suites("v6_robust")
    assert len(main) == 200 and len(rob) == 240
    for jobs, meths, n_seeds in ((main, P["main_methods"], 10), (rob, P["robust_methods"], 6)):
        assert {j["seed"] for j in jobs} == set(range(500, 500 + n_seeds))
        assert len({(j["name"], j["seed"]) for j in jobs}) == len(jobs)
        assert set(Counter(j["name"].rpartition("|")[2] for j in jobs)) == set(meths)
        for j in jobs:
            c, meth = j["cfg"], j["name"].rpartition("|")[2]
            assert c["rounds"] == (20 if j["seed"] < 500 + n_seeds // 2 else 19)
            assert c["method"] == meth and c.get("hp") == meths[meth].get("hp") and "train_subsample" not in c
            assert c["model"] == "gat_res" and c["n_clients"] == 10
        assert all(len(b) == 4 and len({rf.fed_key(j) for j in b}) == 1 for b in rf.plan_bundles(jobs))
    assert all("attack" not in j["cfg"] for j in main)
    assert all(j["cfg"]["attack"] == j["name"].split("|")[2] and j["cfg"]["attack_frac"] == 0.2 for j in rob)
    assert rf.OWNERS["v6_main"] == rf.OWNERS["v6_robust"] == "laptop"


def test_v6_seeds_were_never_used_before():
    """The seeds of the frozen v6 protocol appear in no other results file (tuning, Phase I, Study 1)."""
    P = json.loads((ROOT / "configs/final/protocol_v6.json").read_text())
    new = {int(s) for k in ("main_last_round", "robust_last_round") for s in P[k]}
    for f in (ROOT / "results").glob("*.jsonl"):
        if f.name in ("fl_v6_main.jsonl", "fl_v6_robust.jsonl"):
            continue
        assert not new & {json.loads(x).get("seed") for x in f.read_text(encoding="utf-8").splitlines() if x.strip()}, f.name


@pytest.mark.parametrize("whole, started", [(False, 1), (True, 3)])
def test_whole_federations_finish_once_started(monkeypatch, whole, started):
    """--whole-federations: past the deadline a federation that has started runs to its end (all rules of one federation on one
    machine), and a federation that has not started is not touched. Without the flag the old behaviour stays."""
    import types
    import src.fl.simulate_torch as st
    clock, ran = [0.0], []

    def fake_run(cfg, seed, ckpt_dir=None):
        ran.append(cfg["method"]); clock[0] += 10
        return {"test": {"macro_f1": 0.5, "benign_fpr": 0.1}, "val": None, "secs": 10}
    monkeypatch.setattr(st, "run", fake_run)
    monkeypatch.setattr(rf, "time", types.SimpleNamespace(time=lambda: clock[0]))
    monkeypatch.setattr(rf, "_ARGS", {"threads": 1, "deadline": 5.0, "device": "cpu", "suite": "x", "commit": "c", "whole": whole})
    fed = [{"name": f"s|{m}", "cfg": {"method": m}, "seed": 500} for m in ("fedavg_n", "ca3_v5", "ca3_v6")]
    assert len(rf.work(fed)) == started and len(ran) == started
    assert rf.work(fed) == [] and len(ran) == started             # deadline passed: a new federation never starts


@pytest.mark.parametrize("flag", [[], ["--whole-federations"]])
def test_whole_federations_flag_reaches_the_worker(monkeypatch, tmp_path, flag):
    seen = {}
    monkeypatch.setattr(rf, "ROOT", tmp_path); monkeypatch.setattr(rf, "_ARGS", seen)
    monkeypatch.setattr(rf, "suites", lambda name: [{"name": "s|fedavg_n", "cfg": {"method": "fedavg_n"}, "seed": 500}])
    monkeypatch.setattr(rf, "work", lambda bundle: [])
    monkeypatch.setattr(sys, "argv", ["run_fl.py", "--suite", "x", *flag]); rf.main()
    assert seen["whole"] is bool(flag)
