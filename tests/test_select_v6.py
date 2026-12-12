"""select_v6.py: the pilot's stop rule (plan 2026-12-08) on synthetic VALIDATION curves; test scores are never read."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.select_v6 as SV  # noqa: E402

NAT, SF, AD, A01 = SV.NAT, SV.SIGN, SV.ADAPT, SV.LOW
HP = dict(alpha=0.0, beta=1.0, gamma=0.5, tau=2.0, w_max=0.3)


def wave(level, swing):
    """20 rounds; rounds 11-20 alternate level +- swing/2, so level and swing are exactly the arguments."""
    return [0.1] * 10 + [level + (swing / 2 if t % 2 else -swing / 2) for t in range(10)]


GOOD = {NAT: {"ca3_v5": wave(0.55, 0.34), "v6_r0.5": wave(0.60, 0.17), "v6_r0.25": wave(0.65, 0.05),
              "gamma0": wave(0.60, 0.05), "normclip": wave(0.6, 0.05), "fedavg_n": wave(0.6, 0.05)},
        **{s: {"ca3_v5": wave(0.93, 0.01), "v6_r0.5": wave(0.93, 0.01), "v6_r0.25": wave(0.93, 0.01)} for s in (SF, AD, A01)}}


def write(tmp, curves, change=None, drop=None):
    (tmp / "results/tables").mkdir(parents=True); (tmp / "configs").mkdir()
    with open(tmp / "results/fl_v6_pilot.jsonl", "w") as f:
        for sc, d in curves.items():
            for var, c in d.items():
                for s in (100, 101):
                    if (sc, var, s) == drop:
                        continue
                    c2 = (change or {}).get((sc, var), c)
                    hp = {**HP, "mem_rho": float(var[4:])} if var.startswith("v6_r") else HP
                    f.write(json.dumps({"name": f"{sc}|{var}", "seed": s, "config": {"hp": hp}, "diverged": len(c2) < 20,
                                        "hist": [{"round": t + 1, "val_macro_f1": v, "val_benign_fpr": 0.01, "weights": [0.1] * 10,
                                                  "attacker_mass": 0.0} for t, v in enumerate(c2)],
                                        "n_i": [100] * 10}) + "\n")      # no "test" key: reading it would raise


def run(tmp, monkeypatch, **kw):
    monkeypatch.setattr(SV, "ROOT", tmp); write(tmp, GOOD, **kw); SV.main()
    f = tmp / "configs/ca3_v6_best.json"
    return json.loads(f.read_text()) if f.exists() else None


def test_both_pass_takes_higher_natural_level(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch) == {**HP, "mem_rho": 0.25}
    assert "v6_r0.25" in (tmp_path / "results/tables/v6_pilot.md").read_text(encoding="utf-8")


def test_tie_goes_to_rho_half(tmp_path, monkeypatch):
    assert run(tmp_path, monkeypatch, change={(NAT, "v6_r0.25"): wave(0.60, 0.17)})["mem_rho"] == 0.5


@pytest.mark.parametrize("bad", [
    {(NAT, "v6_r0.25"): wave(0.65, 0.18)},                    # swing above half of 0.34
    {(NAT, "v6_r0.25"): wave(0.55, 0.05)},                    # level not higher than v5's
    {(SF, "v6_r0.25"): wave(0.90, 0.01)},                     # 0.03 below v5 under sign flip
    {(AD, "v6_r0.25"): wave(0.90, 0.01)},                     # 0.03 below v5 under the adaptive attack
    {(AD, "v6_r0.25"): [0.1] * 12},                           # a run that diverged
])
def test_each_criterion_can_fail_a_rho(tmp_path, monkeypatch, bad):
    assert run(tmp_path, monkeypatch, change=bad)["mem_rho"] == 0.5
    table = (tmp_path / "results/tables/v6_pilot.md").read_text(encoding="utf-8")
    assert "v6_r0.25: FAIL" in table and "v6_r0.5: PASS" in table


def test_small_loss_under_attack_and_low_alpha_do_not_fail(tmp_path, monkeypatch):
    ok = {(SF, "v6_r0.25"): wave(0.915, 0.01), (A01, "v6_r0.25"): wave(0.2, 0.3)}   # -0.015 allowed; a=0.1 decides nothing
    assert run(tmp_path, monkeypatch, change=ok)["mem_rho"] == 0.25


def test_neither_passes_stops(tmp_path, monkeypatch, capsys):
    bad = {(NAT, "v6_r0.25"): wave(0.4, 0.05), (NAT, "v6_r0.5"): wave(0.4, 0.05)}
    assert run(tmp_path, monkeypatch, change=bad) is None
    assert "STOP" in capsys.readouterr().out


def test_incomplete_grid_writes_nothing(tmp_path, monkeypatch):
    with pytest.raises(SystemExit):
        run(tmp_path, monkeypatch, drop=(SF, "ca3_v5", 101))
    assert not (tmp_path / "configs/ca3_v6_best.json").exists() and not (tmp_path / "results/tables/v6_pilot.md").exists()
