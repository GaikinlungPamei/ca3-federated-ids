"""Guards: GATv2 + MLP control build, are FL-flattenable (float params only, no BatchNorm), and can overfit a
tiny graph (the standard 'can it learn at all' sanity check)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from src.fl.params import flatten, unflatten  # noqa: E402
from src.models.gat import GAT  # noqa: E402
from src.models.mlp_torch import MLP  # noqa: E402


def _tiny_graph(n=64, d=8, k=3, seed=0):
    """Labels depend on a NEIGHBOUR's feature, so only a model that uses edges can fit them perfectly."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g)
    src = torch.arange(n); dst = torch.roll(src, 1)
    ei = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    y = (x[dst, 0] > 0).long() + (x[:, 1] > 0).long()           # 3 classes
    return x, ei, y


@pytest.mark.parametrize("cls", [GAT, MLP])
def test_forward_shape_and_flatten_roundtrip(cls):
    x, ei, y = _tiny_graph()
    m = cls(8, 3)
    assert m(x, ei).shape == (64, 3)
    v, spec = flatten(m)                                          # raises if any int buffer (e.g. BatchNorm)
    unflatten(m, v + 0.0, spec)
    assert len(v) == sum(p.numel() for p in m.parameters())      # every float tensor is a trainable parameter
    assert len(v) * 4 < 1_000_000                                 # < 1 MB of float32 per update (Architecture §6.1)


def test_gat_overfits_tiny_graph():
    torch.manual_seed(0)
    x, ei, y = _tiny_graph()
    m = GAT(8, 3, hidden=32, heads=2, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    for _ in range(300):
        opt.zero_grad(); loss = torch.nn.functional.cross_entropy(m(x, ei), y); loss.backward(); opt.step()
    acc = (m(x, ei).argmax(1) == y).float().mean().item()
    assert acc > 0.95, acc


def test_fedprox_term_keeps_local_model_closer_to_global():
    """With a large proximal weight mu, local training drifts less from the global parameters."""
    from torch_geometric.data import Data
    from src.fl.client import local_train
    x, ei, y = _tiny_graph()
    g = [Data(x=x, edge_index=ei, y=y)]
    m = MLP(8, 3, hidden=8, heads=2, dropout=0.0)
    w0, spec = flatten(m)
    drift = {}
    for mu in (0.0, 10.0):
        w, _ = local_train(m, w0, spec, g, 3, epochs=30, lr=0.01, mu=mu, batch_graphs=1, seed=0)
        drift[mu] = float(np.linalg.norm(w - w0))
    assert drift[10.0] < 0.5 * drift[0.0]


def test_residual_dropedge_gat_builds_and_defaults_unchanged():
    x, ei, y = _tiny_graph()
    m0 = GAT(8, 3); torch.manual_seed(0); m1 = GAT(8, 3)
    assert sum(p.numel() for p in m0.parameters()) == sum(p.numel() for p in m1.parameters())   # defaults: same model
    r = GAT(8, 3, residual=True, drop_edge=0.5)
    assert sum(p.numel() for p in r.parameters()) > sum(p.numel() for p in m0.parameters())     # skip projections
    r.train(); assert r(x, ei).shape == (64, 3)
    r.eval(); a = r(x, ei); b = r(x, ei); assert torch.allclose(a, b)                          # no DropEdge at eval
    flatten(r)
