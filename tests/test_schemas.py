import dataclasses

import numpy as np

from src.common.schemas import ClientUpdate, RunConfig


def test_client_update_carries_no_data_fields():
    names = {f.name for f in dataclasses.fields(ClientUpdate)}
    assert not names & {"X", "y", "data", "labels", "graphs"}


def test_run_config_hash_is_stable_and_sensitive():
    a = RunConfig("s", "n", "fedavg_n", 0); b = RunConfig("s", "n", "fedavg_n", 0); c = RunConfig("s", "n", "fedavg_n", 1)
    assert a.config_hash() == b.config_hash() != c.config_hash()
    ClientUpdate(0, np.zeros(3, np.float32), 10, 1)


def test_superseded_rules_match_all_given_fields():
    from src.common.io import is_superseded
    rules = [{"file": "central_gat.jsonl", "dataset": "edge_iiotset", "git_commit": "bad1", "reason": "bug"}]
    assert is_superseded({"dataset": "edge_iiotset", "git_commit": "bad1", "seed": 0}, "central_gat.jsonl", rules)
    assert not is_superseded({"dataset": "edge_iiotset", "git_commit": "good"}, "central_gat.jsonl", rules)
    assert not is_superseded({"dataset": "edge_iiotset", "git_commit": "bad1"}, "other.jsonl", rules)
