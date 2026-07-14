import torch
import torch.nn as nn
import torch.nn.functional as F


class SheafCollabEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers, dropout):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(in_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.lin_in = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(max(num_layers - 1, 1))]
        )
        self.lin_out = nn.Linear(hidden_dim, out_dim)
        self.dropout = dropout

    def _build_adj(self, x, edge_index, edge_self_loop):
        n = x.size(0)
        if edge_index is None:
            adj = torch.ones(n, n, device=x.device)
            adj.fill_diagonal_(0)
        else:
            row, col = edge_index
            pair = torch.cat([x[row], x[col]], dim=-1)
            weight = torch.sigmoid(self.edge_mlp(pair)).view(-1)
            adj = torch.zeros(n, n, device=x.device)
            adj[row, col] = weight
        if edge_self_loop:
            adj = adj + torch.eye(n, device=x.device)
        return adj

    def forward(self, x, edge_index=None, edge_self_loop=True):
        adj = self._build_adj(x, edge_index, edge_self_loop)
        deg = adj.sum(dim=1, keepdim=True).clamp_min(1.0)
        h = self.lin_in(x)
        for layer in self.layers:
            h = adj @ h / deg
            h = layer(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
        return self.lin_out(h)


class HyperNetwork(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, dropout):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.mlp(x)
