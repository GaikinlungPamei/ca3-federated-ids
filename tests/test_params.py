import numpy as np
import pytest

torch = pytest.importorskip("torch")
from src.fl.params import flatten, unflatten  # noqa: E402


def test_roundtrip_exact():
    m = torch.nn.Sequential(torch.nn.Linear(4, 3), torch.nn.LayerNorm(3), torch.nn.Linear(3, 2))
    v, spec = flatten(m)
    unflatten(m, v * 0 + 1.5, spec)
    v2, _ = flatten(m)
    assert np.allclose(v2, 1.5)


def test_batchnorm_rejected():
    with pytest.raises(ValueError):
        flatten(torch.nn.BatchNorm1d(3))
