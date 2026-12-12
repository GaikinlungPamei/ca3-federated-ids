"""Torch MLP with the SAME widths as the GAT (in -> 256 -> 64 -> C, LayerNorm, ELU, dropout): the fair
"does the graph help?" control (RQ1). Takes (x, edge_index, ...) and ignores the edges, so the exact same training
and FL code runs it. No BatchNorm (FL invariant 8)."""
from torch import nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, in_dim: int, n_classes: int, hidden: int = 64, heads: int = 4, dropout: float = 0.3):
        super().__init__()
        self.l1 = nn.Linear(in_dim, hidden * heads)        # matches GATv2 layer-1 output width
        self.l2 = nn.Linear(hidden * heads, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, n_classes)
        self.dropout = dropout

    def forward(self, x, edge_index=None, edge_attr=None):
        h = F.dropout(F.elu(self.l1(x)), self.dropout, self.training)
        h = F.elu(self.norm(self.l2(h)))
        return self.head(h)
