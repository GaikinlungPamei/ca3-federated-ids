"""Smoke + determinism + resume guards for src/fl/simulate_torch.py on a tiny synthetic processed dataset."""
import json

import numpy as np
import pytest

pytest.importorskip("torch_geometric")
import src.fl.simulate_torch as S  # noqa: E402

pytestmark = pytest.mark.smoke


@pytest.fixture()
def toy_root(tmp_path, monkeypatch):
    rng = np.random.default_rng(0); C, d = 4, 6
    mu = rng.standard_normal((C, d)) * 2
    for sp, n in [("train", 3000), ("val", 600), ("test", 600)]:
        y = rng.integers(0, C, n)
        X = (mu[y] + rng.standard_normal((n, d))).astype(np.float32)
        src = np.array([f"10.0.0.{i % 40}" for i in range(n)]); dst = np.array([f"10.0.1.{i % 9}" for i in range(n)])
        p = tmp_path / "data/processed/toy"; p.mkdir(parents=True, exist_ok=True)
        np.savez(p / f"{sp}.npz", X=X, y=y, src=src, dst=dst, row_id=np.arange(n), feature_names=np.array([f"f{i}" for i in range(d)]),
                 classes=np.array(["benign", "a", "b", "c"]))
    monkeypatch.setattr(S, "ROOT", tmp_path)
    S._CACHE.clear()
    return tmp_path


CFG = dict(dataset="toy", model="mlp", graph="flow_host", n_clients=3, rounds=3, group_size=128, k_neigh=4,
           min_client_rows=200, hidden=8, heads=2, lr=0.01)


def _strip(r):
    """Everything that must be bit-identical for the same seed (wall-clock timings excluded)."""
    hist = [{k: v for k, v in h.items() if k != "secs"} for h in r["hist"]]
    return json.dumps({"test": r["test"], "hist": hist, "local": r["client_local_test_macro_f1"]}, sort_keys=True)


@pytest.mark.parametrize("model,method", [("mlp", "fedavg_n"), ("gat", "ca3_robust")])
def test_runs_and_same_seed_is_identical(toy_root, model, method):
    cfg = {**CFG, "model": model, "method": method,
           "hp": dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.5) if method == "ca3_robust" else {}}
    a = S.run(cfg, seed=1); S._CACHE.clear(); b = S.run(cfg, seed=1)
    assert _strip(a) == _strip(b)
    assert a["test"]["acc"] > 0.3 and len(a["hist"]) == 3                     # above 4-class chance (0.25)
    w = np.array(a["hist"][-1]["weights"]); assert np.isclose(w.sum(), 1, atol=1e-3) and (w >= 0).all()


def test_resume_from_checkpoint_matches_uninterrupted(toy_root):
    full = S.run(CFG, seed=2, ckpt_dir=toy_root / "ck_full")
    S._CACHE.clear()
    part = S.run({**CFG, "rounds": 2}, seed=2, ckpt_dir=toy_root / "ck_part")      # "disconnect" after 2 rounds
    ck = next((toy_root / "ck_part").glob("*.npz"))
    target = toy_root / "ck_part" / f"{S.cfg_hash({**S.DEFAULTS, **CFG})}_s2.npz"
    ck.replace(target)                                                            # same run key as the full config
    S._CACHE.clear()
    resumed = S.run(CFG, seed=2, ckpt_dir=toy_root / "ck_part")
    nos = lambda h: [{k: v for k, v in x.items() if k != "secs"} for x in h]
    assert nos(part["hist"][:2]) == nos(full["hist"][:2])
    assert _strip(resumed) == _strip(full)


def test_scale_attack_runs_and_marks_attacker(toy_root):
    r = S.run({**CFG, "attack": "scale", "attack_frac": 0.34, "method": "median"}, seed=3)
    assert r["malicious"] and len(r["hist"]) >= 1


def test_ca3_ctx_runs_with_head_layout(toy_root):
    hp = dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.5, rho=1.0, smooth=1.0)
    r = S.run({**CFG, "method": "ca3_ctx", "hp": hp}, seed=4)
    assert r["test"]["acc"] > 0.3 and np.isclose(sum(r["hist"][-1]["weights"]), 1, atol=1e-3)
    from src.models.mlp_torch import MLP
    from src.fl.params import flatten
    _, spec = flatten(MLP(6, 4, hidden=8, heads=2))
    L = S.head_layout(spec)
    assert L["head_w"][1:] == (4, 8) and L["head_b"][1] == 4 and L["head_b"][0] == L["head_w"][0] + 32


def test_dp_modes_run_and_report_epsilon(toy_root):
    pytest.importorskip("dp_accounting")
    r = S.run({**CFG, "method": "fedavg_equal", "rounds": 2, "dp": {"mode": "central", "clip": 1.0, "z": 1.0}}, seed=5)
    assert np.isfinite(r["epsilon"]) and r["epsilon"] > 0
    with pytest.raises(ValueError):
        S.run({**CFG, "method": "ca3_v4", "rounds": 1, "hp": dict(alpha=0, beta=1, gamma=1, tau=2, w_max=0.5),
               "dp": {"mode": "central", "clip": 1.0, "z": 1.0}}, seed=5)
    r2 = S.run({**CFG, "rounds": 2, "local_epochs": 1,
                "dp": {"mode": "dpsgd", "clip": 1.0, "z": 1.0, "batch_windows": 2}}, seed=5)
    assert np.isfinite(r2["epsilon"]) and r2["test"] is not None
    r3 = S.run({**CFG, "rounds": 1, "local_epochs": 1, "dp": {"mode": "dpsgd", "clip": 1.0, "z": 0.0}}, seed=5)
    assert r3["epsilon"] == float("inf")                                   # z = 0 -> clipping only, no guarantee


def test_target_epsilon_sets_noise_and_is_met(toy_root):
    pytest.importorskip("dp_accounting")
    r = S.run({**CFG, "rounds": 2, "local_epochs": 1,
               "dp": {"mode": "dpsgd", "clip": 1.0, "target_eps": 8.0, "batch_windows": 2}}, seed=6)
    assert r["dp_z"] > 0 and r["epsilon"] <= 8.0 + 1e-6
    assert "upd_norm_med" in r["hist"][-1]


def test_adaptive_attack_lies_and_flips(toy_root):
    """Phase II: the adaptive attacker reports 10x its size; honest sites report the truth; ca3_v5 runs."""
    r = S.run({**CFG, "attack": "adaptive", "attack_frac": 0.34, "method": "ca3_v5",
               "hp": dict(alpha=0.0, beta=1.0, gamma=0.5, tau=2.0, w_max=0.5)}, seed=6)
    assert r["malicious"] and not r["diverged"]
    for k in range(len(r["n_i"])):
        want = 10 * r["n_i"][k] if k in r["malicious"] else r["n_i"][k]
        assert r["n_reported"][k] == want


def test_hist_logs_per_site_norms_and_cosines(toy_root):
    """Phase II diagnostics: every round logs each site's update length and its cosine with the coordinate-wise
    median update. Logged only; never used by aggregation."""
    r = S.run(CFG, seed=7)
    for h in r["hist"]:
        assert len(h["upd_norms"]) == 3 and len(h["cos_med"]) == 3
        assert all(v >= 0 for v in h["upd_norms"]) and all(-1.0 <= c <= 1.0 for c in h["cos_med"])
        assert np.isclose(h["upd_norm_med"], np.median(h["upd_norms"]), atol=1e-4)


# ---------------------------------------------------------------- CA3-v6: the round loop keeps the memory
V5HP = dict(alpha=0.0, beta=1.0, gamma=0.5, tau=2.0, w_max=0.5)
CFG5 = {**CFG, "n_clients": 5, "rounds": 4, "min_client_rows": 150, "method": "ca3_v5", "hp": V5HP}
CFG6 = {**CFG5, "method": "ca3_v6", "hp": {**V5HP, "mem_rho": 0.25}}


def _no_mem(r):
    return [{k: v for k, v in h.items() if k not in ("secs", "z_mem")} for h in r["hist"]]


def test_v6_memory_is_handed_from_round_to_round(toy_root, monkeypatch):
    """Round t must receive exactly the running score of round t-1 (None in round 1); the config stays memory-free."""
    from src.fl.aggregators import ca3_v6_scores
    got, made = [], []
    real = S.aggregate

    def spy(method, W, g, n, a, hp):
        got.append(None if hp["z_prev"] is None else np.array(hp["z_prev"])); made.append(ca3_v6_scores(W, g, n, hp))
        return real(method, W, g, n, a, hp)
    monkeypatch.setattr(S, "aggregate", spy)
    r = S.run(CFG6, seed=8)
    assert len(got) == 4 and got[0] is None
    for t in range(1, 4):
        assert np.array_equal(got[t], made[t - 1])
        assert np.allclose(r["hist"][t]["z_mem"], made[t], atol=1e-3)
    assert r["config"]["hp"] == CFG6["hp"]


def test_v6_rho_one_run_equals_v5_run(toy_root):
    a = S.run(CFG5, seed=8)
    b = S.run({**CFG5, "method": "ca3_v6", "hp": {**V5HP, "mem_rho": 1.0}}, seed=8)
    assert _no_mem(a) == _no_mem(b) and json.dumps(a["test"]) == json.dumps(b["test"])   # json: NaN == NaN
    assert "z_mem" not in a["hist"][0]                        # other rules log nothing new


def test_v6_resume_keeps_the_memory(toy_root):
    full = S.run(CFG6, seed=8, ckpt_dir=toy_root / "ck6_full")
    v5 = S.run(CFG5, seed=8)
    assert [h["weights"] for h in full["hist"][1:]] != [h["weights"] for h in v5["hist"][1:]]   # memory has an effect
    S.run({**CFG6, "rounds": 2}, seed=8, ckpt_dir=toy_root / "ck6_part")                        # stop after 2 rounds
    ck = next((toy_root / "ck6_part").glob("*.npz"))
    ck.replace(toy_root / "ck6_part" / f"{S.cfg_hash({**S.DEFAULTS, **CFG6})}_s8.npz")
    resumed = S.run(CFG6, seed=8, ckpt_dir=toy_root / "ck6_part")
    assert _strip(resumed) == _strip(full)
