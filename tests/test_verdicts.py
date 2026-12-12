"""Verdict rules on synthetic results: non-inferiority margin, INCOMPLETE below 6 seeds, ablation direction."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import scripts.verdicts as V  # noqa: E402

BASE = [0.80, 0.82, 0.81, 0.79, 0.83, 0.80]
JIT = [0.011, 0.009, 0.012, 0.010, 0.008, 0.013]


def _write(tmp, suite, runs):
    (tmp / "results").mkdir(exist_ok=True)
    with open(tmp / f"results/fl_{suite}.jsonl", "w") as f:
        for name, f1s in runs.items():
            for i, v in enumerate(f1s):
                f.write(json.dumps({"name": name, "seed": 300 + i,
                                    "test": {"macro_f1": v, "benign_fpr": 0.01, "rare_recall": v}}) + "\n")


def test_rq2_noninferiority_and_incomplete(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    _write(tmp_path, "m", {"s|fedavg_n": BASE, "s|ca3_v4": [b + j for b, j in zip(BASE, JIT)],
                           "s|ca3_ctx": [b - 0.05 + j for b, j in zip(BASE, JIT)],
                           "t|fedavg_n": BASE[:3], "t|ca3_v4": BASE[:3]})
    rows, _ = V.rq2("m")
    get = lambda s, m, met: next(r for r in rows if r["setting"] == s and r["method"] == m and r["metric"] == met)
    assert get("s", "ca3_v4", "macro_f1")["verdict"] == "non-inferior and better"
    assert get("s", "ca3_ctx", "macro_f1")["verdict"] == "NOT non-inferior (macro-F1 CI entirely below 0)"
    assert get("t", "ca3_v4", "macro_f1")["verdict"].startswith("INCOMPLETE")


def test_rq4_direction(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    _write(tmp_path, "a", {"x|v4": BASE, "x|noV": [b - 0.1 + j for b, j in zip(BASE, JIT)],
                           "x|withT": [b + j - 0.0105 for b, j in zip(BASE, JIT)]})
    rows, lines = V.rq4("a")
    assert all(r["verdict"] == "effect" for r in rows if r["method"] == "noV")          # removing V hurts
    assert all(r["verdict"] == "no measurable effect" for r in rows if r["method"] == "withT")
    assert any("noV: matters" in l for l in lines) and any("withT: no measurable effect" in l for l in lines)


def test_rq4_reverse_effect_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    _write(tmp_path, "r", {"x|v4": BASE, "x|noV": [b + 0.1 + j for b, j in zip(BASE, JIT)]})   # better WITHOUT V
    rows, lines = V.rq4("r")
    assert all(r["verdict"] == "reverse effect" for r in rows)
    assert any("noV: no measurable effect in any setting; REVERSE effect (removing it helps)" in l for l in lines)


def test_v5_vs_v4_rules(tmp_path, monkeypatch):
    """P3: clean settings test v5 > v4 (Holm within the family); attack settings test non-inferiority to v4."""
    monkeypatch.setattr(V, "ROOT", tmp_path)
    _write(tmp_path, "c", {"s|ca3_v4": BASE, "s|ca3_v5": [b + 0.05 + j for b, j in zip(BASE, JIT)]})
    rows, lines = V.v5_vs_v4("c", "clean")
    assert rows[0]["verdict"] == "v5 > v4" and any("v5 > v4" in l for l in lines)
    _write(tmp_path, "a", {"x|ca3_v4": BASE, "x|ca3_v5": [b - 0.01 + j - 0.0105 for b, j in zip(BASE, JIT)],
                           "y|ca3_v4": BASE, "y|ca3_v5": [b - 0.05 + j for b, j in zip(BASE, JIT)]})
    rows, _ = V.v5_vs_v4("a", "attack")
    v = {r["setting"]: r["verdict"] for r in rows}
    assert v["x"] == "non-inferior to v4" and v["y"] == "NOT non-inferior to v4"


def test_rq3_adaptive_is_tested(tmp_path, monkeypatch):
    monkeypatch.setattr(V, "ROOT", tmp_path)
    _write(tmp_path, "r", {"t|adaptive|fedavg_n": [0.1, 0.12, 0.08, 0.11, 0.09, 0.1],
                           "t|adaptive|ca3_v5": [b + j for b, j in zip(BASE, JIT)]})
    rows, _ = V.rq3("r")
    assert next(r for r in rows if r["method"] == "ca3_v5")["verdict"] == "CA3 > FedAvg"
