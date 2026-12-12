"""select_v5.py: gamma for CA3-v5 from VALIDATION only (tuning seeds), ties to the smaller gamma, refuses to
choose from an incomplete grid. Synthetic results under a temporary ROOT."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.select_v5 as SV  # noqa: E402

SCEN = ["a=0.5|clean", "a=0.5|scale", "a=0.5|sign_flip", "natural|clean", "a=0.5|adaptive"]


def _write(tmp, vals: dict, drop: tuple = ()):
    (tmp / "results").mkdir(exist_ok=True); (tmp / "configs").mkdir(exist_ok=True)
    with open(tmp / "results/fl_v5_tune.jsonl", "w") as f:
        for g, v in vals.items():
            for sc in SCEN:
                for s in (100, 101):
                    if (g, sc, s) in drop:
                        continue
                    hp = dict(alpha=0.0, beta=1.0, gamma=g, tau=2.0, w_max=0.3)
                    f.write(json.dumps({"name": f"ton_iot|{sc}|gamma={g}|ca3_v5", "seed": s, "test": None,
                                        "val": {"macro_f1": v}, "config": {"hp": hp}}) + "\n")
        f.write(json.dumps({"name": "ton_iot|a=0.5|adaptive|fedavg_n", "seed": 100, "test": None,
                            "val": {"macro_f1": 0.99}, "config": {"hp": {}}}) + "\n")   # reference, never selected


def test_picks_best_mean_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "ROOT", tmp_path)
    _write(tmp_path, {0.5: 0.7, 1.0: 0.8, 2.0: 0.6})
    SV.main()
    hp = json.loads((tmp_path / "configs/ca3_v5_best.json").read_text())
    assert hp == dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.3)


def test_tie_goes_to_smaller_gamma(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "ROOT", tmp_path)
    _write(tmp_path, {0.5: 0.8, 1.0: 0.8, 2.0: 0.6})
    SV.main()
    assert json.loads((tmp_path / "configs/ca3_v5_best.json").read_text())["gamma"] == 0.5


def test_incomplete_grid_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(SV, "ROOT", tmp_path)
    _write(tmp_path, {0.5: 0.7, 1.0: 0.8, 2.0: 0.9}, drop=((2.0, "natural|clean", 101),))
    with pytest.raises(SystemExit):
        SV.main()
    assert not (tmp_path / "configs/ca3_v5_best.json").exists()
