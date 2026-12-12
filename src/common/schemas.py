"""Shared data models. Keep small and stable: ADD fields, never rename.
Aggregators keep the plain NumPy signature; these dataclasses wrap data around them."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class DatasetSpec:
    """Loaded from configs/datasets/<name>.yaml. src/dst/time columns are for graph edges ONLY."""
    name: str
    label_col: str
    classes: list[str]                 # index 0 = benign / normal
    src_col: str | None = None
    dst_col: str | None = None
    time_col: str | None = None
    drop_cols: list[str] = field(default_factory=list)
    # dataset-specific cleaning rules from the data audit
    drop_classes: list[str] = field(default_factory=list)          # classes removed entirely (e.g. Edge MITM)
    repair_shift_right_1: list[str] = field(default_factory=list)  # classes whose rows are shifted one column left
    text_len_cols: list[str] = field(default_factory=list)         # free-text cols -> identity-free length/special-char features
    presence_cols: list[str] = field(default_factory=list)         # deny-listed cols -> 0/1 'is present' flag only (e.g. ports)


@dataclass
class ProcessedSplit:
    """One cleaned, scaled split. meta holds endpoint/time arrays that must never become features."""
    X: np.ndarray                      # float32 (n, d), scaled with TRAIN statistics
    y: np.ndarray                      # int64 (n,)
    meta: dict[str, np.ndarray]
    feature_names: list[str]


@dataclass
class ClientShard:
    client_id: int
    graph_ids: list[int]
    n_samples: int                     # number of nodes (flows) -> n_i
    n_attack: int                      # nodes with y > 0      -> T_i
    class_counts: list[int]


@dataclass
class ClientUpdate:
    """The ONLY object that leaves a client. No data, no labels."""
    client_id: int
    params: np.ndarray                 # float32 flat vector (src/fl/params.py)
    n_samples: int
    n_attack: int                      # self-reported; may be a lie (threat model)
    train_loss: float = float("nan")
    is_malicious: bool = False         # simulation bookkeeping; aggregators must NEVER read it


@dataclass
class AggregationResult:
    params: np.ndarray
    weights: np.ndarray                # (K,) convex weights actually used
    signals: dict[str, np.ndarray] = field(default_factory=dict)


@dataclass
class RunConfig:
    """One experiment = RunConfig + seed. Data/partition/attackers depend only on the seed."""
    suite: str
    name: str
    method: str
    seed: int
    dataset: str = "ciciot2023"
    model: str = "mlp_np"              # mlp_np | mlp_torch | gat
    graph: str = "none"                # none | flow_host | knn
    n_clients: int = 10
    rounds: int = 20
    local_epochs: int = 1
    alpha_dir: float = 0.5
    mu: float = 0.0
    hp: dict = field(default_factory=dict)
    poison: dict | None = None         # {"clients": [...], "mode": "scale"|"labelflip"|"lie_T"}
    dp: dict | None = None             # {"clip": C, "noise_multiplier": sigma}

    def config_hash(self) -> str:
        return hashlib.sha1(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:12]


@dataclass
class RoundLog:
    round: int
    val_macro_f1: float
    val_acc: float
    weights: list[float]
    val_benign_fpr: float = float("nan")
    bytes_up: int = 0
    secs: float = 0.0


@dataclass
class RunResult:
    """One line of results/<suite>.jsonl."""
    config: RunConfig
    test: dict
    val: dict
    hist: list[RoundLog]
    n_i: list[int]
    T: list[float]
    secs: float
    git_commit: str = "unknown"
    epsilon: float | None = None


@dataclass
class ExplanationRecord:
    dataset: str
    method: str
    seed: int
    client_id: int
    group_id: int
    node_idx: int
    true_label: int
    pred_label: int
    fidelity_pos: float
    fidelity_neg: float
    characterization: float
    sparsity: float
    top_edges: list[tuple[int, int, float]] = field(default_factory=list)
    top_features: list[tuple[str, float]] = field(default_factory=list)


# Defaults for older JSONL lines that predate these fields.
LEGACY_DEFAULTS = {"dataset": "ciciot2023", "model": "mlp_np", "graph": "none"}
