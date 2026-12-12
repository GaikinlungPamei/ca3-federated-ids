"""Flatten a torch model's FLOAT parameters to one float32 vector and back, so every aggregator stays a
pure function on (K, P) arrays. Integer buffers (e.g. BatchNorm counters) are
rejected: BN must not be used in FL models."""
import numpy as np


def param_spec(model):
    spec = []
    for name, t in model.state_dict().items():
        if not t.is_floating_point():
            raise ValueError(f"non-float buffer {name!r}: remove BatchNorm / int buffers from FL models")
        spec.append((name, tuple(t.shape), t.numel()))
    return spec


def flatten(model) -> tuple[np.ndarray, list]:
    spec = param_spec(model)
    sd = model.state_dict()
    vec = np.concatenate([sd[n].detach().cpu().numpy().ravel() for n, _, _ in spec]).astype(np.float32)
    return vec, spec


def unflatten(model, vec: np.ndarray, spec) -> None:
    import torch
    sd, i = {}, 0
    for name, shape, n in spec:
        sd[name] = torch.from_numpy(np.asarray(vec[i:i + n], dtype=np.float32).reshape(shape)); i += n
    assert i == len(vec), "vector length does not match model"
    model.load_state_dict(sd)
