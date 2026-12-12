"""2-layer GATv2 for node (flow) classification.
No BatchNorm: its running stats would be averaged wrongly in FL.
Optional: residual=True adds a linear skip of each node's own input inside both GATv2 layers
(the node can keep its own evidence); drop_edge > 0 randomly removes that fraction of edges at TRAINING time
(DropEdge), so the model cannot lean entirely on neighbours. Defaults reproduce the original model exactly."""
import torch
from torch import nn
import torch.nn.functional as F


class GAT(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, heads: int = 4,
                 dropout: float = 0.3, edge_dim: int | None = None, residual: bool = False, drop_edge: float = 0.0):
        super().__init__()
        from torch_geometric.nn import GATv2Conv   # imported here so the module loads without PyG
        self.conv1 = GATv2Conv(in_dim, hidden, heads=heads, dropout=dropout, edge_dim=edge_dim, residual=residual)
        self.conv2 = GATv2Conv(hidden * heads, hidden, heads=1, dropout=dropout, edge_dim=edge_dim, residual=residual)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)
        self.dropout, self.drop_edge = dropout, drop_edge

    def forward(self, x, edge_index, edge_attr=None):
        if self.training and self.drop_edge > 0 and edge_index.numel():
            from torch_geometric.utils import dropout_edge
            edge_index, mask = dropout_edge(edge_index, p=self.drop_edge, force_undirected=True)
            edge_attr = edge_attr[mask] if edge_attr is not None else None
        h = F.elu(self.conv1(x, edge_index, edge_attr))
        h = F.dropout(h, self.dropout, self.training)
        h = F.elu(self.norm(self.conv2(h, edge_index, edge_attr)))
        return self.head(h)
