"""Resumable federated experiment runner for torch/GAT suites: one JSON line per finished run in
results/fl_<suite>.jsonl, finished runs are skipped, and every run
checkpoints each round to checkpoints/fl/<suite>/, so a dropped Colab session loses at most one round.

  python scripts/run_fl.py --suite s24_smoke --budget 600
  python scripts/run_fl.py --suite fl_baselines --budget 3000 --procs 2          # laptop CPU
  python scripts/run_fl.py --suite fl_baselines --budget 3000 --device cuda       # Colab GPU (procs 1)

Seeds: tuning 100-101 (design / hyperparameters, validation only); development tables 200-202; final seeds are
frozen in configs/final/ and were never used before.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import json
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common.io import append_jsonl, read_results  # noqa: E402

TUNE, DEV = [100, 101], [200, 201, 202]
CA3_DAY1 = dict(alpha=0.0, beta=1.0, gamma=1.0, tau=2.0, w_max=0.3)


def J(name, cfg, seed):
    return {"name": name, "cfg": cfg, "seed": seed}


def suites(name: str) -> list[dict]:
    """Suite name -> list of jobs. Add suites here (one place, reviewed in git).
    Run-name convention: '<scenario parts>|<method>' (method LAST), used to pair runs across methods."""
    out = []
    if name == "s24_smoke":                                   # GAT/MLP plug-in check: 3 clients, 3 rounds
        for model in ["mlp", "gat"]:
            out.append(J(f"{model}|fedavg_n", dict(dataset="ton_iot", model=model, n_clients=3, rounds=3,
                                                   method="fedavg_n", train_subsample=30_000), 100))
    elif name == "s26_scale":                                 # timing / memory: K = 10 and 20, 10 rounds
        for K in [10, 20]:
            for d in ["ton_iot", "edge_iiotset"]:
                out.append(J(f"{d}|K={K}|fedavg_n", dict(dataset=d, model="gat", n_clients=K, rounds=10, method="fedavg_n"), 100))
    elif name == "s26_hp":                                    # FedAvg local hyperparameters on VALIDATION (tuning seed)
        for d in ["ton_iot", "edge_iiotset"]:
            for lr in [1e-3, 3e-3]:
                for E in [1, 2]:
                    out.append(J(f"{d}|lr={lr}|E={E}|fedavg_n", dict(dataset=d, model="gat", rounds=20, method="fedavg_n",
                                                                     lr=lr, local_epochs=E, batch_graphs=1), 100))
    elif name == "s26_hp_res":                                # check: the local training settings still fit gat_res (VAL)
        for d in ["ton_iot", "edge_iiotset"]:
            out.append(J(f"{d}|gat_res|lr=0.003|E=2|fedavg_n", dict(dataset=d, model="gat_res", method="fedavg_n"), 100))
    elif name == "s28_baselines":                             # baselines with the gat_res model; fl_baselines = plain GAT, abandoned
        mu = best_mu("ton_iot")
        for s in DEV:
            for meth, extra in [("fedavg_n", {}), ("fedavg_equal", {}), ("fedprox", {"method": "fedavg_n", "mu": mu}),
                                ("median", {}), ("trimmed", {}), ("multikrum", {}), ("normclip", {})]:
                out.append(J(f"ton_iot|gat_res|a=0.5|{meth}", {"dataset": "ton_iot", "model": "gat_res", "method": meth, **extra}, s))
    elif name == "s46_dp_tune":                               # DP options B/A calibrated on VALIDATION (tuning seed)
        base = dict(dataset="ton_iot", method="fedavg_n", group_size=64)
        for C in [0.5, 1.0, 2.0]:                               # per-window gradient clip (norms ~1-2, measured)
            out.append(J(f"ton_iot|g64|dpsgd|eps=4|C={C}|fedavg_n",
                         {**base, "dp": {"mode": "dpsgd", "clip": C, "target_eps": 4.0, "batch_windows": 16}}, 100))
        out.append(J("ton_iot|g64|nodp|fedavg_n", base, 100))   # reference + update-norm scale for option A
        out.append(J("ton_iot|nodp|fedavg_equal", dict(dataset="ton_iot", method="fedavg_equal"), 100))
    elif name == "s48_dp_sweep":                              # eps sweep, dev seeds, descriptive (n=3)
        C = best_dp_clip(); Cs = site_clip()
        meths = [("fedavg_n", {})]
        try:
            meths.append(("ca3_v4", {"hp": load_best("ca3_v4")}))
        except RuntimeError:
            print("note: ca3_v4 not selected yet (s33_tune) -> added on a later call")
        for s in DEV:
            for meth, mx in meths:
                base = {"dataset": "ton_iot", "group_size": 64, "method": meth, **mx}
                out.append(J(f"ton_iot|g64|nodp|{meth}", base, s))
                for e in [float("inf"), 8.0, 4.0, 2.0, 1.0]:
                    out.append(J(f"ton_iot|g64|dpsgd|eps={e}|{meth}",
                                 {**base, "dp": {"mode": "dpsgd", "clip": C, "target_eps": e, "batch_windows": 16}}, s))
            for e in [float("inf"), 8.0, 4.0, 2.0, 1.0]:      # option A: site-level DP-FedAvg (expected to fail at K=10)
                out.append(J(f"ton_iot|site|central|eps={e}|fedavg_equal",
                             {"dataset": "ton_iot", "method": "fedavg_equal",
                              "dp": {"mode": "central", "clip": Cs, "target_eps": e}}, s))
    elif name.startswith("final_"):                           # frozen protocol (configs/final/protocol.json)
        P = json.loads((ROOT / "configs/final/protocol.json").read_text())
        common = {"model": P["model"], "rounds": P["rounds"], "n_clients": P["n_clients"]}
        if name in ("final_main", "final_main_mlp"):
            model = "mlp" if name.endswith("mlp") else P["model"]
            for s in P["seeds"]:
                for tag, st in P["main_settings"].items():
                    for meth, mx in P["methods"].items():
                        out.append(J(f"{tag}|{model}|{meth}", {**common, "model": model, "method": meth, **st, **mx}, s))
        elif name == "final_robust":
            for s in P["seeds"]:
                for tag, st in P["robust_settings"].items():
                    for att in P["attacks"]:
                        for meth, mx in P["methods"].items():
                            out.append(J(f"{tag}|{att}|{meth}", {**common, "method": meth, **st, **mx,
                                                                 "attack": att, "attack_frac": P["attack_frac"]}, s))
        elif name == "final_ablation":
            for s in P["seeds"]:
                for tag, st in P["ablation_settings"].items():
                    for var, vx in P["ablation_variants"].items():
                        cfg = {**common, **st, **vx}
                        if "attack" in st:
                            cfg["attack_frac"] = P["attack_frac"]
                        out.append(J(f"{tag}|{var}", cfg, s))
        elif name == "final_dp":                              # RQ5 on final seeds 300-302 (protocol §3 "if time allows"),
            C = best_dp_clip(); Cs = site_clip()               # same design as s48 (descriptive); clips from validation
            for s in P["seeds"][:3]:
                for meth in ["fedavg_n", "ca3_v4"]:
                    base = {**common, "dataset": "ton_iot", "alpha_dir": 0.5, "group_size": 64, "method": meth,
                            **P["methods"][meth]}
                    out.append(J(f"ton_iot|g64|nodp|{meth}", base, s))
                    for e in [float("inf"), 8.0, 4.0, 2.0, 1.0]:
                        out.append(J(f"ton_iot|g64|dpsgd|eps={e}|{meth}",
                                     {**base, "dp": {"mode": "dpsgd", "clip": C, "target_eps": e, "batch_windows": 16}}, s))
                for e in [float("inf"), 8.0, 4.0, 2.0, 1.0]:
                    out.append(J(f"ton_iot|site|central|eps={e}|fedavg_equal",
                                 {**common, "dataset": "ton_iot", "alpha_dir": 0.5, "method": "fedavg_equal",
                                  "dp": {"mode": "central", "clip": Cs, "target_eps": e}}, s))
        else:
            raise ValueError(f"unknown suite {name}")
    elif name == "s53_scaling":                               # client scaling; protocol.json hyperparameters as frozen, no tuning
        P = json.loads((ROOT / "configs/final/protocol.json").read_text())
        for s in P["seeds"][:3]:                              # descriptive (n = 3); K = 50 runs last
            for K in [10, 20, 50]:
                extra = {"min_client_rows": 64} if K == 50 else {}   # 300 is infeasible at K = 50, alpha 0.5 (measured)
                for meth in ["fedavg_n", "fedprox", "ca3_v4", "ca3_ctx"]:
                    out.append(J(f"ton_iot|a=0.5|K={K}|{meth}",
                                 {"model": P["model"], "rounds": P["rounds"], "dataset": "ton_iot", "alpha_dir": 0.5,
                                  "n_clients": K, **extra, "method": meth, **P["methods"][meth]}, s))
    elif name == "s28_fedprox_mu":                            # FedProx mu on VALIDATION (tuning seed)
        for d in ["ton_iot", "edge_iiotset"]:
            for mu in [0.001, 0.01, 0.1]:
                out.append(J(f"{d}|mu={mu}|fedprox", dict(dataset=d, method="fedavg_n", mu=mu), 100))
    elif name == "fl_baselines":                              # one non-IID setting, dev seeds, GAT host graph
        mu = best_mu("ton_iot")
        for s in DEV:
            for meth, extra in [("fedavg_n", {}), ("fedavg_equal", {}), ("fedprox", {"method": "fedavg_n", "mu": mu}),
                                ("median", {}), ("trimmed", {}), ("multikrum", {}), ("normclip", {})]:
                out.append(J(f"ton_iot|a=0.5|{meth}", {"dataset": "ton_iot", "method": meth, **extra}, s))
    elif name == "s31_traces":                                # weight traces, tuning seed, clean vs attacked
        for att in [None, "scale", "sign_flip"]:
            for meth in ["ca3_robust", "ca3_v4", "ca3_ctx"]:
                hp = {**CA3_DAY1, **({"rho": 1.0, "smooth": 1.0} if meth == "ca3_ctx" else {})}
                out.append(J(f"ton_iot|a=0.5|{att or 'clean'}|{meth}", dict(dataset="ton_iot", model="gat_res", method=meth,
                                                                          hp=hp, attack=att), 100))
    elif name == "s33_tune":                                  # CA3 hyperparameters on VALIDATION, tuning seeds
        base = dict(CA3_DAY1)
        v4 = [("base", base)] + [(f"{k}={v}", {**base, k: v}) for k, vals in
                                 [("tau", [1.0, 4.0]), ("gamma", [0.5, 2.0]), ("beta", [0.0]), ("alpha", [0.5]),
                                  ("w_max", [0.2, 0.5])] for v in vals]
        ctx = [(f"rho={r}", {**base, "rho": r, "smooth": 1.0}) for r in [0.5, 1.0, 2.0]]
        # Second pass (added after the first pass selected gamma=0.5 for v4): ctx re-tuned at the selected v4 setting so the
        # v4-vs-ctx comparison differs ONLY in the class-context head (rho), not in gamma
        ctx += [(f"g0.5_rho={r}", {**base, "gamma": 0.5, "rho": r, "smooth": 1.0}) for r in [0.5, 1.0, 2.0]]
        scen = [("a=0.5|clean", dict(alpha_dir=0.5)), ("a=0.5|scale", dict(alpha_dir=0.5, attack="scale")),
                ("a=0.5|sign_flip", dict(alpha_dir=0.5, attack="sign_flip")), ("natural|clean", dict(partition="natural"))]
        common = dict(dataset="ton_iot", model="gat_res", rounds=15, train_subsample=50_000)
        for s in TUNE:
            for sc, extra in scen:
                for tag, hp in v4:
                    out.append(J(f"ton_iot|{sc}|{tag}|ca3_v4", {**common, **extra, "method": "ca3_v4", "hp": hp}, s))
                for tag, hp in ctx:
                    out.append(J(f"ton_iot|{sc}|{tag}|ca3_ctx", {**common, **extra, "method": "ca3_ctx", "hp": hp}, s))
                out.append(J(f"ton_iot|{sc}|fedavg_n", {**common, **extra, "method": "fedavg_n"}, s))   # reference
    elif name in ("s34_edge", "s35_ton"):                    # CA3 vs baselines, dev seeds, GAT + MLP
        d = "edge_iiotset" if name == "s34_edge" else "ton_iot"
        mu = best_mu(d)
        methods = [("fedavg_n", {}), ("fedavg_equal", {}), ("fedprox", {"method": "fedavg_n", "mu": mu}),
                   ("median", {}), ("trimmed", {}), ("multikrum", {}), ("normclip", {}),
                   ("ca3_robust", {"hp": CA3_DAY1})]
        for m in ("ca3_v4", "ca3_ctx"):                       # added automatically once s33_tune has selected them
            try:
                methods.append((m, {"hp": load_best(m)}))
            except RuntimeError:
                print(f"note: {m}_best.json not selected yet (s33_tune) -> {m} runs are added on a later call")
        settings = [(f"a={a}", {"alpha_dir": a}) for a in (0.1, 0.5, 1.0)]
        if d == "ton_iot":
            settings.append(("natural", {"partition": "natural"}))
        for model in ["gat_res", "mlp"]:
            for s in DEV:
                for tag, extra in settings:
                    for meth, mx in methods:
                        cfg = {"dataset": d, "model": model, "method": meth, **extra, **mx}
                        out.append(J(f"{d}|{model}|{tag}|{meth}", cfg, s))
    elif name == "v5_diag":                                   # Phase II: per-site length/direction parts of V,
        D5 = json.loads((ROOT / "configs/final/protocol.json").read_text())["methods"]["ca3_v4"]["hp"]  # tuning seeds,
        scen = [("natural|clean", dict(partition="natural")), ("a=0.5|clean", dict(alpha_dir=0.5)),       # full data
                ("a=0.5|sign_flip", dict(alpha_dir=0.5, attack="sign_flip"))]
        for s in TUNE:
            for sc, extra in scen:
                for meth in ["ca3_v4", "ca3_v5"]:             # same CA3-v4 values: only the length reference differs
                    out.append(J(f"ton_iot|{sc}|{meth}", dict(dataset="ton_iot", model="gat_res", rounds=20,
                                                               method=meth, hp=dict(D5), **extra), s))
    elif name == "v5_tune":                                   # Phase II: CA3-v5 gamma on VALIDATION, tuning
        D5 = json.loads((ROOT / "configs/final/protocol.json").read_text())["methods"]["ca3_v4"]["hp"]  # seeds, s33_tune setup
        scen = [("a=0.5|clean", dict(alpha_dir=0.5)), ("a=0.5|scale", dict(alpha_dir=0.5, attack="scale")),
                ("a=0.5|sign_flip", dict(alpha_dir=0.5, attack="sign_flip")), ("natural|clean", dict(partition="natural")),
                ("a=0.5|adaptive", dict(alpha_dir=0.5, attack="adaptive"))]
        common = dict(dataset="ton_iot", model="gat_res", rounds=15, train_subsample=50_000)   # = s33_tune
        for s in TUNE:
            for sc, extra in scen:
                for g in (0.5, 1.0, 2.0):
                    out.append(J(f"ton_iot|{sc}|gamma={g}|ca3_v5", {**common, **extra, "method": "ca3_v5",
                                                                   "hp": {**D5, "gamma": g}}, s))
            ad = dict(alpha_dir=0.5, attack="adaptive")       # references for the new attack only (s33_tune has the rest)
            out.append(J("ton_iot|a=0.5|adaptive|fedavg_n", {**common, **ad, "method": "fedavg_n"}, s))
            out.append(J("ton_iot|a=0.5|adaptive|gamma=0.5|ca3_v4", {**common, **ad, "method": "ca3_v4", "hp": dict(D5)}, s))
    elif name in ("v5_main", "v5_robust"):                    # Phase II final runs: frozen protocol_v5.json,
        f = ROOT / "configs/final/protocol_v5.json"           # fresh seeds (clean 400-409, attacks 400-405; seed
        if not f.exists():                                    # choice 2026-12-05), same run names as final_*
            raise RuntimeError("configs/final/protocol_v5.json is not frozen yet: run v5_tune + select_v5 first")
        P = json.loads(f.read_text())
        common = {"model": P["model"], "rounds": P["rounds"], "n_clients": P["n_clients"]}
        for s in P["main_seeds" if name == "v5_main" else "robust_seeds"]:
            if name == "v5_main":
                for tag, st in P["main_settings"].items():
                    for meth, mx in P["methods"].items():
                        out.append(J(f"{tag}|{P['model']}|{meth}", {**common, "method": meth, **st, **mx}, s))
            else:
                for tag, st in P["robust_settings"].items():
                    for att in P["attacks"]:
                        for meth, mx in P["methods"].items():
                            out.append(J(f"{tag}|{att}|{meth}", {**common, "method": meth, **st, **mx, "attack": att,
                                                                 "attack_frac": P["attack_frac"]}, s))
    elif name == "v6_pilot":                                  # CA3-v6 pilot: does a memory stop v5's swing? Tuning
        P = json.loads((ROOT / "configs/final/protocol_v5.json").read_text())   # seeds, full data, VALIDATION only; the
        v5 = P["methods"]["ca3_v5"]["hp"]                     # stop rule is applied by scripts/select_v6.py
        common = {"model": P["model"], "rounds": P["rounds"], "n_clients": P["n_clients"]}
        core = [("ca3_v5", {"method": "ca3_v5", "hp": dict(v5)})]
        core += [(f"v6_r{r}", {"method": "ca3_v6", "hp": {**v5, "mem_rho": r}}) for r in (0.5, 0.25)]
        refs = [("gamma0", {"method": "ca3_v5", "hp": {**v5, "gamma": 0.0}}), ("normclip", {"method": "normclip"}),
                ("fedavg_n", {"method": "fedavg_n"})]         # gamma0 = penalty off (cause check); decide nothing
        low, half, nat = (P["main_settings"][f"ton_iot|{t}"] for t in ("a=0.1", "a=0.5", "natural"))
        scen = [("ton_iot|natural|clean", nat, core + refs)]
        scen += [(f"ton_iot|a=0.5|{att}", {**half, "attack": att, "attack_frac": P["attack_frac"]}, core)
                 for att in ("sign_flip", "adaptive")]
        scen.append(("ton_iot|a=0.1|clean", low, core))
        for s in TUNE:
            for tag, st, variants in scen:
                for var, vx in variants:
                    out.append(J(f"{tag}|{var}", {**common, **st, **vx}, s))
    elif name in ("v6_main", "v6_robust"):                    # Study 2 final runs: frozen protocol_v6.json, fresh seeds;
        P = json.loads((ROOT / "configs/final/protocol_v6.json").read_text())   # half of them stop after round 20, half after
        part = name[3:]                                       # round 19, so a two-round swing cannot decide the result
        cells = list(P["main_settings"].items()) if part == "main" else             [(f"{tag}|{att}", {**st, "attack": att, "attack_frac": P["attack_frac"]})
             for tag, st in P["robust_settings"].items() for att in P["attacks"]]
        for s, last in P[f"{part}_last_round"].items():
            common = {"model": P["model"], "rounds": last, "n_clients": P["n_clients"]}
            for tag, st in cells:
                for meth, mx in P[f"{part}_methods"].items():
                    run = f"{tag}|{P['model']}|{meth}" if part == "main" else f"{tag}|{meth}"     # names as in v5_*
                    out.append(J(run, {**common, "method": meth, **st, **mx}, int(s)))
    else:
        raise ValueError(f"unknown suite {name}")
    return out


def best_mu(dataset: str) -> float:
    """FedProx mu selected by best final-round VALIDATION macro-F1 in suite s28_fedprox_mu (tuning seed only)."""
    rows = [r for r in read_results(ROOT / "results/fl_s28_fedprox_mu.jsonl") if r["name"].startswith(dataset + "|")]
    if not rows:
        raise RuntimeError("run suite s28_fedprox_mu first (mu must be chosen on validation)")
    best = max(rows, key=lambda r: r["val"]["macro_f1"])
    return float(best["config"]["mu"])


def best_dp_clip() -> float:
    """Per-window clip C for DP-SGD: best final VALIDATION macro-F1 at eps=4 in s46_dp_tune (tuning seed)."""
    rows = [r for r in read_results(ROOT / "results/fl_s46_dp_tune.jsonl") if "|dpsgd|" in r["name"]]
    if not rows:
        raise RuntimeError("run suite s46_dp_tune first")
    return float(max(rows, key=lambda r: r["val"]["macro_f1"] if r["val"] else -1)["config"]["dp"]["clip"])


def site_clip() -> float:
    """Option-A clip = median client update norm of the non-DP FedAvg-equal tuning run (standard DP-FedAvg practice)."""
    rows = [r for r in read_results(ROOT / "results/fl_s46_dp_tune.jsonl") if r["name"] == "ton_iot|nodp|fedavg_equal"]
    if not rows:
        raise RuntimeError("run suite s46_dp_tune first")
    return float(np.median([h["upd_norm_med"] for h in rows[0]["hist"]]))


def load_best(method: str) -> dict:
    """Validation-selected CA3 hyperparameters (configs/<method>_best.json, chosen on suite s33_tune). Refuses to guess."""
    f = ROOT / "configs" / f"{method}_best.json"
    if not f.exists():
        raise RuntimeError(f"{f.name} missing: it is selected on suite s33_tune by a Phase-I script that is not part of this repository")
    return json.loads(f.read_text())


def fed_key(job):
    c = job["cfg"]
    return json.dumps([c.get(k) for k in ("dataset", "model", "graph", "partition", "alpha_dir", "n_clients", "attack",
                                          "attack_frac", "train_subsample")] + [job["seed"]], default=str)


def plan_bundles(todo: list[dict], reverse: bool = False) -> list[list[dict]]:
    """Group jobs that share one federation (fed_key), in suite order. reverse=True returns the federations last-first:
    in a laptop/Colab hand-over the second machine works from the other end, so the two never start the same
    federation. Jobs inside a federation keep their order (all methods of one federation run on one machine)."""
    bundles = {}
    for j in todo:
        bundles.setdefault(fed_key(j), []).append(j)
    out = list(bundles.values())
    return out[::-1] if reverse else out


def git_commit():
    """HEAD short hash, plus '-dirty' when src/, scripts/ or configs/ hold uncommitted (or untracked) changes, so a run
    record never claims a commit that lacks the code that produced it. results/ is excluded: runs append to it."""
    try:
        h = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
        st = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "scripts", "configs"],
                                     text=True).strip()
        return h + ("-dirty" if st else "")
    except Exception:
        return "unknown"


_ARGS = {}


def work(bundle):
    """Run a list of jobs that share one federation, sequentially, in this worker (graphs built once)."""
    import torch
    torch.set_num_threads(_ARGS["threads"])
    from src.fl.simulate_torch import run
    res = []
    for i, job in enumerate(bundle):
        if time.time() > _ARGS["deadline"] and not (i and _ARGS.get("whole")):   # whole: a started federation is finished
            break
        cfg = {**job["cfg"], "device": _ARGS["device"]}
        ck = ROOT / "checkpoints/fl" / _ARGS["suite"]
        r = run(cfg, job["seed"], ckpt_dir=ck)
        rec = {"suite": _ARGS["suite"], "name": job["name"], "seed": job["seed"], "git_commit": _ARGS["commit"],
               "device": _ARGS["device"], **r}
        if _ARGS.get("write_here"):                         # single-process mode: write immediately
            append_jsonl(ROOT / f"results/fl_{_ARGS['suite']}.jsonl", rec)
        if job["seed"] in TUNE:                             # tuning seeds: show VALIDATION only (selection hygiene)
            v = r["val"] or {}
            print(f"[{job['name']} s{job['seed']}] VAL macro-F1 {v.get('macro_f1', float('nan')):.4f} ({r['secs']}s)", flush=True)
        else:
            t = r["test"] or {}
            print(f"[{job['name']} s{job['seed']}] test macro-F1 {t.get('macro_f1', float('nan')):.4f} "
                  f"FPR {t.get('benign_fpr', float('nan')):.4f} ({r['secs']}s)", flush=True)
        res.append(rec)
    return res


def init(args):
    _ARGS.update(args)


# Which machine appends to which results file. Two machines appending to one JSONL file would duplicate runs and
# collide in git, and the Colab copy of the code may be older than the laptop's, so the runner itself enforces this.
# Hand-over: v5_main stays owned by Colab; while Colab has no GPU the laptop runs it with --force-owner --reverse
# (other end of the job list).
OWNERS = {"final_main": "colab", "final_robust": "laptop", "final_ablation": "laptop", "final_main_mlp": "laptop",
          "s53_scaling": "laptop", "final_dp": "laptop",
          "v5_diag": "laptop", "v5_tune": "laptop", "v5_robust": "laptop", "v5_main": "colab",   # Phase II
          "v6_pilot": "laptop", "v6_robust": "laptop", "v6_main": "laptop"}   # v6_main: one Colab hour helps with --force-owner


def on_colab() -> bool:
    return bool(os.environ.get("COLAB_RELEASE_TAG")) or Path("/content").is_dir()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--suite", required=True)
    ap.add_argument("--budget", type=float, default=1800, help="stop STARTING new runs after this many seconds")
    ap.add_argument("--procs", type=int, default=1); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--force-owner", action="store_true", help="run a suite owned by the other machine (hand-over)")
    ap.add_argument("--reverse", action="store_true",
                    help="start from the last federation (hand-over: the second machine works from the other end)")
    ap.add_argument("--whole-federations", action="store_true",
                    help="after --budget, finish the federation that has started (all its rules on one machine)")
    a = ap.parse_args()
    owner, here = OWNERS.get(a.suite), ("colab" if on_colab() else "laptop")
    if owner and owner != here and not a.force_owner:
        raise SystemExit(f"{a.suite} is run on the {owner}; nothing was run here. "
                         "Use --force-owner to run it on this machine anyway.")
    if a.device.startswith("cuda"):
        import torch
        if not torch.cuda.is_available():                   # e.g. Colab GPU quota exhausted -> CPU-only runtime
            raise SystemExit("NO GPU in this runtime (Colab: GPU usage limit reached?). Nothing was run. "
                             "Wait for the quota to reset, or run this suite on the laptop with --device cpu.")
    out = ROOT / f"results/fl_{a.suite}.jsonl"
    done = {(r["name"], r["seed"]) for r in read_results(out)}
    todo = [j for j in suites(a.suite) if (j["name"], j["seed"]) not in done]
    bundles = plan_bundles(todo, reverse=a.reverse)
    print(f"{a.suite}: {len(done)} done, {len(todo)} to go in {len(bundles)} federations"
          + (" (last federation first)" if a.reverse else ""), flush=True)
    args = {"suite": a.suite, "device": a.device, "threads": a.threads, "commit": git_commit(),
            "deadline": time.time() + a.budget, "whole": a.whole_federations}
    finished = []
    if a.procs <= 1 or a.device != "cpu":
        init({**args, "write_here": True})
        for b in bundles:
            finished += work(b)
    else:                                                   # workers return records; ONLY this process writes
        with Pool(a.procs, initializer=init, initargs=(args,)) as pool:
            for recs in pool.imap_unordered(work, bundles):
                for rec in recs:
                    append_jsonl(out, rec)
                finished += recs
    print(f"finished {len(finished)} runs this call; remaining {len(todo) - len(finished)}")


if __name__ == "__main__":
    main()
