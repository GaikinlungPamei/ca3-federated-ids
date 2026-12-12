"""Tests for dashboard/build_dashboard.py: run logs -> the compact data the results dashboard draws (small synthetic records)."""
import json
import math

import pytest

from dashboard import build_dashboard as B


def rec(name, seed, rounds=2, f1s=None, test=True, mal=(), diverged=False, n=(100, 400, 200)):
    """A synthetic run record with the fields the builder reads (3 sites, 3 classes)."""
    k = len(n)
    f1s = f1s or [0.1 * (i + 1) for i in range(rounds)]
    hist = [{"round": i + 1, "val_macro_f1": f1s[i], "val_benign_fpr": 0.05, "weights": [0.12345, 0.5, 0.37655],
             "attacker_mass": 0.12345 if mal else 0.0, "upd_norms": [1.23456, 5.5, 3.0]} for i in range(rounds)]
    ds, part, alpha, atk = {"TN": ("ton_iot", "natural", 0.5, None), "T01": ("ton_iot", "dirichlet", 0.1, None),
                            "T.sign_flip": ("ton_iot", "dirichlet", 0.5, "sign_flip")}[name.split("|")[0]]
    return {"name": name, "seed": seed, "diverged": diverged, "malicious": list(mal), "n_i": list(map(float, n)),
            "n_reported": [float(x) * (10 if i in mal else 1) for i, x in enumerate(n)], "classes": ["normal", "ddos", "xss"],
            "config": {"dataset": ds, "partition": part, "alpha_dir": alpha, "attack": atk, "rounds": rounds, "n_clients": k},
            "test": {"macro_f1": 0.6, "benign_fpr": 0.01, "recall": [0.9, 0.5, 0.25]} if test else None, "hist": hist}


def test_setting_key_matches_paper_keys():
    assert B.setting_key({"dataset": "ton_iot", "partition": "natural", "alpha_dir": 0.5, "attack": None}) == "TN"
    assert B.setting_key({"dataset": "edge_iiotset", "partition": "dirichlet", "alpha_dir": 0.1, "attack": None}) == "E01"
    assert B.setting_key({"dataset": "edge_iiotset", "partition": "dirichlet", "alpha_dir": 0.5, "attack": None}) == "E05"
    assert B.setting_key({"dataset": "ton_iot", "partition": "dirichlet", "alpha_dir": 0.5, "attack": "sign_flip"}) == "T.sign_flip"


def test_compact_run_keeps_every_round_and_rounds_values():
    c = B.compact_run(rec("T.sign_flip|ca3_v5", 400, rounds=2, mal=(1,)), study=1)
    assert (c["s"], c["k"], c["r"], c["seed"], c["R"]) == (1, "T.sign_flip", "ca3_v5", 400, 2)
    assert len(c["f1"]) == 2 and len(c["w"]) == 2 and len(c["un"]) == 2
    assert c["w"][0] == [0.123, 0.5, 0.377]
    assert c["am"] == [0.123, 0.123] and c["mal"] == [1]
    assert c["nrep"] == [100, 4000, 200] and c["ntrue"] == [100, 400, 200]
    assert (c["tf1"], c["tfpr"], c["rec"]) == (0.6, 0.01, [0.9, 0.5, 0.25])


def test_diverged_run_counts_as_worst_case():
    c = B.compact_run(rec("TN|fedavg_n", 400, test=False, diverged=True), study=1)
    assert (c["tf1"], c["tfpr"], c["rec"]) == (0.0, 1.0, None)


def test_nan_in_log_becomes_null_and_json_stays_valid():
    r = rec("TN|fedavg_n", 400)
    r["hist"][1]["weights"][0] = float("nan")
    c = B.compact_run(r, study=1)
    assert c["w"][1][0] is None
    json.dumps(c, allow_nan=False)


def test_paired_ci_hand_computed():
    p = B.paired_ci([1, 2, 3], [0, 0, 0])          # d = 1,2,3: mean 2, sd 1, t(0.975, 2) = 4.3027 -> half 2.4841
    assert p["d"] == pytest.approx(2.0)
    assert p["lo"] == pytest.approx(-0.4841, abs=1e-4) and p["hi"] == pytest.approx(4.4841, abs=1e-4)
    assert (p["wins"], p["losses"], p["n"]) == (3, 0, 3)


def two_rule_runs():
    """Study 2 natural split, FedAvg and CA3-v5, seeds 1-4; seeds 1-2 stop after round 4, seeds 3-4 after round 3.
    Test macro-F1: FedAvg 0.5 + 0.1 seed, CA3-v5 0.4 + 0.11 seed, so CA3-v5 - FedAvg = -0.1 + 0.01 seed."""
    out = []
    for seed, R in ((1, 4), (2, 4), (3, 3), (4, 3)):
        for rule, base in (("fedavg_n", 0.5), ("ca3_v5", 0.4)):
            r = rec(f"TN|{rule}", seed, rounds=R, f1s=[base + 0.01 * i for i in range(R)])
            r["test"]["macro_f1"] = base + 0.1 * seed + (0.01 * seed if rule == "ca3_v5" else 0.0)
            out.append(r)
    return out


def test_summary_means_paired_difference_and_common_rounds():
    s = B.summarize({2: two_rule_runs()})["2"]["TN"]
    assert s["fedavg_n"]["mu"] == pytest.approx(0.75) and s["ca3_v5"]["mu"] == pytest.approx(0.675)
    assert s["ca3_v5"]["d"]["d"] == pytest.approx(-0.075) and s["fedavg_n"]["d"] is None
    assert len(s["ca3_v5"]["cf1"]) == 3                       # only rounds that every run reached
    assert s["ca3_v5"]["cf1"][0] == pytest.approx(0.4)


def test_summary_halves_split_by_stop_round():
    h = B.summarize({2: two_rule_runs()})["2"]["TN"]["ca3_v5"]["halves"]
    assert set(h) == {"r4", "r3"}                             # one entry per stop round present in the runs
    assert h["r4"]["n"] == 2 and h["r3"]["n"] == 2
    assert h["r4"]["d"] == pytest.approx(-0.085) and h["r3"]["d"] == pytest.approx(-0.065)


def test_clean_setting_has_no_attacker_curve():
    s = B.summarize({1: [rec("TN|fedavg_n", 1), rec("TN|fedavg_n", 2)]})["1"]["TN"]["fedavg_n"]
    assert s["cam"] is None


def test_attack_setting_has_attacker_curve():
    s = B.summarize({1: [rec("T.sign_flip|fedavg_n", 1, mal=(1,)), rec("T.sign_flip|fedavg_n", 2, mal=(1,))]})
    assert s["1"]["T.sign_flip"]["fedavg_n"]["cam"] == pytest.approx([0.12345, 0.12345])


def test_recall_follows_the_runs_class_list():
    s = B.summarize({1: [rec("TN|fedavg_n", 1), rec("TN|fedavg_n", 2)]})["1"]["TN"]["fedavg_n"]
    assert s["rec"] == pytest.approx([0.9, 0.5, 0.25])


def test_largest_site_curve_uses_true_sizes():
    s = B.summarize({1: [rec("TN|fedavg_n", 1), rec("TN|fedavg_n", 2)]})["1"]["TN"]["fedavg_n"]
    assert s["cbig"] == pytest.approx([0.5, 0.5])             # site 1 holds 400 of 700 records; its weight is 0.5


def test_parse_macros_reads_numbers_and_intervals(tmp_path):
    p = tmp_path / "n.tex"
    p.write_text("\\expandafter\\def\\csname rv@mu.TN.ca3_v5\\endcsname{\\ensuremath{0.687}}\n"
                 "\\expandafter\\def\\csname rv@P1.TN.ci\\endcsname{\\ensuremath{[+0.012,\\,+0.120]}}\n"
                 "\\expandafter\\def\\csname rv@P1.TN.n\\endcsname{10}\n", encoding="utf-8")
    m = B.parse_macros(p)
    assert m["mu.TN.ca3_v5"] == [0.687] and m["P1.TN.ci"] == [0.012, 0.12] and m["P1.TN.n"] == []


def test_check_against_paper_stops_on_a_mismatch(tmp_path):
    summary = B.summarize({1: [rec("TN|fedavg_n", 1), rec("TN|fedavg_n", 2)]})
    good, bad = tmp_path / "good.tex", tmp_path / "bad.tex"
    good.write_text("\\expandafter\\def\\csname rv@mu.TN.fedavg_n\\endcsname{\\ensuremath{0.600}}\n", encoding="utf-8")
    bad.write_text("\\expandafter\\def\\csname rv@mu.TN.fedavg_n\\endcsname{\\ensuremath{0.700}}\n", encoding="utf-8")
    assert B.check_against_paper(summary, good, None) == 1
    with pytest.raises(AssertionError):
        B.check_against_paper(summary, bad, None)


def test_swing_is_mean_change_from_round_11():
    f1s = [0.5] * 10 + [0.2, 0.6, 0.2, 0.6]                  # changes after round 11: 0.4, 0.4, 0.4
    c = B.compact_run(rec("TN|ca3_v5", 1, rounds=14, f1s=f1s), study=1)
    assert math.isclose(c["sw"], 0.4, abs_tol=1e-9)
