"""Flower ClientApp / ServerApp + run_simulation entry point (adapter; Flower 1.39 Message API, verified
against the installed package 2026-10-13). Needs `flwr[simulation]` (Ray): Python 3.12 venv locally, or Colab.

Same building blocks as the in-house simulator, so one config should reproduce it within seed noise:
  client  = src.fl.client.local_train on ONLY its own graphs (simulate_torch.client_data(cfg, seed, partition-id))
  server  = AggregatorStrategy -> src.fl.aggregators.aggregate ; central val evaluation via evaluate_fn
Config reaches every (Ray) process through the env var IOTFL_FLWR_CFG = path of a JSON file {cfg, seed},
because run_simulation() passes no run_config.

  python -m src.fl.strategies.flower_app --dataset ton_iot --method ca3_robust --clients 10 --rounds 3
"""
from __future__ import annotations

import json
import os

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from flwr.serverapp import Grid, ServerApp

ENV = "IOTFL_FLWR_CFG"


def _cfg():
    with open(os.environ[ENV], encoding="utf-8") as fh:
        d = json.load(fh)
    from src.fl.simulate_torch import DEFAULTS
    return {**DEFAULTS, **d["cfg"]}, int(d["seed"])


client_app = ClientApp()
_LOCAL: dict = {}                                                  # per-process cache of this client's own graphs


@client_app.train()
def train(msg: Message, context: Context) -> Message:
    from src.fl.client import local_train
    from src.fl.params import flatten, unflatten
    from src.fl.simulate_torch import client_data, make_model, plan
    cfg, seed = _cfg()
    k = int(context.node_config["partition-id"])
    key = ("client", k, seed, json.dumps(cfg, sort_keys=True, default=str))
    if key not in _LOCAL:                                         # build ONLY this client's graphs, once per process
        _LOCAL.clear(); _LOCAL[key] = client_data(cfg, seed, k)
    c = _LOCAL[key]; C = len(plan(cfg, seed)["classes"])
    model = make_model(cfg, c["graphs"][0].x.shape[1], C, 0)
    model.load_state_dict(msg.content["arrays"].to_torch_state_dict())
    w_global, spec = flatten(model)
    rnd = int(msg.content["config"]["server-round"])
    w, loss = local_train(model, w_global, spec, c["graphs"], C, cfg["local_epochs"], cfg["lr"], cfg["mu"],
                          cfg["batch_graphs"], seed=seed * 100_000 + (rnd - 1) * 100 + k)
    unflatten(model, w, spec)
    metrics = MetricRecord({"train_loss": float(loss), "num-examples": int(c["n"]), "n-attack": int(c["n_attack"]),
                            "partition-id": k})
    return Message(content=RecordDict({"arrays": ArrayRecord(model.state_dict()), "metrics": metrics}), reply_to=msg)


server_app = ServerApp()


@server_app.main()
def main(grid: Grid, context: Context) -> None:
    from src.fl.params import flatten
    from src.fl.server import evaluate_global
    from src.fl.strategies.flower_ca3 import AggregatorStrategy
    cfg, seed = _cfg()
    from src.fl.simulate_torch import eval_graphs, make_model, plan, _data
    P = plan(cfg, seed); fed = {"val": eval_graphs(cfg, "val"), "C": P["C"]}
    model = make_model(cfg, _data(cfg["dataset"])["train"]["X"].shape[1], P["C"], seed)  # same init as in-house
    _, spec = flatten(model)
    hist = []

    def evaluate_fn(server_round: int, arrays: ArrayRecord):
        model.load_state_dict(arrays.to_torch_state_dict())
        w, _ = flatten(model)
        r = evaluate_global(model, w, spec, fed["val"], fed["C"])
        hist.append({"round": server_round, "val_macro_f1": round(r["macro_f1"], 5), "val_acc": round(r["acc"], 5)})
        return MetricRecord({"val_macro_f1": float(r["macro_f1"]), "val_acc": float(r["acc"])})

    K = cfg["n_clients"]
    strategy = AggregatorStrategy(method=cfg["method"], hp=cfg["hp"], fraction_train=1.0, fraction_evaluate=0.0,
                                  min_train_nodes=K, min_available_nodes=K)
    strategy.start(grid=grid, initial_arrays=ArrayRecord(model.state_dict()), num_rounds=cfg["rounds"],
                   evaluate_fn=evaluate_fn)
    out = os.environ.get("IOTFL_FLWR_OUT")
    if out:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump({"hist": hist, "weights": strategy.weight_log}, fh)


def run_flower(cfg: dict, seed: int, workdir, num_cpus: int = 1) -> dict:
    """Run one config through Flower's simulation engine and return {hist, weights}."""
    from flwr.simulation import run_simulation
    os.makedirs(workdir, exist_ok=True)
    cpath = os.path.join(workdir, "cfg.json"); opath = os.path.join(workdir, "out.json")
    with open(cpath, "w", encoding="utf-8") as fh:
        json.dump({"cfg": cfg, "seed": seed}, fh)
    os.environ[ENV], os.environ["IOTFL_FLWR_OUT"] = cpath, opath
    run_simulation(server_app=server_app, client_app=client_app, num_supernodes=cfg["n_clients"],
                   backend_config={"client_resources": {"num_cpus": num_cpus, "num_gpus": 0.0}})
    with open(opath, encoding="utf-8") as fh:
        return json.load(fh)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="ton_iot"); ap.add_argument("--method", default="fedavg_n")
    ap.add_argument("--clients", type=int, default=3); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--model", default="mlp"); ap.add_argument("--graph", default="flow_host")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--subsample", type=int, default=None)
    ap.add_argument("--workdir", default="checkpoints/flower")
    a = ap.parse_args()
    hp = {"alpha": 0.0, "beta": 1.0, "gamma": 1.0, "tau": 2.0, "w_max": 0.3} if a.method.startswith("ca3") else {}
    cfg = {"dataset": a.dataset, "method": a.method, "n_clients": a.clients, "rounds": a.rounds, "model": a.model,
           "graph": a.graph, "hp": hp, "train_subsample": a.subsample}
    print(json.dumps(run_flower(cfg, a.seed, a.workdir), indent=1))
