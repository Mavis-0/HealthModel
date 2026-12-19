"""Shared HealthModel graph network and training helpers."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class HealthModel(nn.Module):
    def __init__(self, n_reg, n_target, hidden=8, dropout=0.3):
        super().__init__()
        self.n_reg = n_reg
        self.hidden = hidden
        self.gat = GATConv(1, hidden, heads=1, dropout=dropout)
        self.fc = nn.Linear(n_reg * hidden, n_target)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        lat = F.elu(self.gat(x, edge_index))
        lat = self.drop(lat)
        pred = self.fc(lat.view(-1))
        return lat, pred


def build_edge_index(X_reg, thr=0.3, max_e=400):
    """Build regulator correlation graph; fallback to top-1 neighbor if empty."""
    corr = np.abs(np.corrcoef(X_reg.T))
    np.fill_diagonal(corr, 0)
    corr = np.nan_to_num(corr, nan=0.0)
    n = corr.shape[0]
    rows, cols = np.where((corr > thr) & (np.eye(n) == 0))
    if len(rows) == 0:
        for i in range(n):
            j = int(np.argmax(corr[i]))
            if i != j:
                rows = np.append(rows, [i, j])
                cols = np.append(cols, [j, i])
    if len(rows) > max_e * 2:
        idx = np.random.choice(len(rows), max_e * 2, replace=False)
        rows, cols = rows[idx], cols[idx]
    return torch.tensor(np.stack([rows, cols]), dtype=torch.long)


def split(n, r=(0.8, 0.1, 0.1)):
    idx = np.random.permutation(n)
    t1 = int(n * r[0])
    t2 = int(n * (r[0] + r[1]))
    return idx[:t1], idx[t1:t2], idx[t2:]
