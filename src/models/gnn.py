"""
src/models/gnn.py
------------------
PyTorch Geometric GNN architecture for molecular property prediction.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear
from torch_geometric.nn import GCNConv, global_mean_pool


class MolGNN(torch.nn.Module):
    """Simple GCN-based regressor for molecular graphs."""

    def __init__(self, in_channels: int, hidden: int = 128, out_channels: int = 1, n_layers: int = 3):
        super().__init__()
        self.convs = torch.nn.ModuleList()
        self.bns   = torch.nn.ModuleList()

        self.convs.append(GCNConv(in_channels, hidden))
        self.bns.append(BatchNorm1d(hidden))
        for _ in range(n_layers - 1):
            self.convs.append(GCNConv(hidden, hidden))
            self.bns.append(BatchNorm1d(hidden))

        self.head = Linear(hidden, out_channels)

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index)))
        x = global_mean_pool(x, batch)
        return self.head(x)
