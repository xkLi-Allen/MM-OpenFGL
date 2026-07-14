import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import add_self_loops


def _random_walk_pe(edge_index: torch.Tensor, num_nodes: int, walk_length: int) -> torch.Tensor:
    device = edge_index.device
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index
    deg = torch.bincount(row, minlength=num_nodes).float().to(device)
    deg_inv = 1.0 / deg.clamp(min=1)

    adj = torch.zeros(num_nodes, num_nodes, device=device)
    adj[row, col] = 1.0
    transition = adj * deg_inv.unsqueeze(0)

    pe = torch.zeros(num_nodes, walk_length, device=device)
    cur = torch.eye(num_nodes, device=device)
    for k in range(walk_length):
        cur = cur @ transition
        pe[:, k] = cur.diagonal()
    return pe


class GFSEEncoder(nn.Module):
    def __init__(self, rw_steps: int, hidden_dim: int, pse_dim: int,
                 num_layers: int = 4, heads: int = 4):
        super().__init__()
        self.rw_steps = rw_steps
        self.hidden_dim = hidden_dim
        self.pse_dim = pse_dim

        self.rw_proj = nn.Linear(rw_steps, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=heads,
            dim_feedforward=hidden_dim * 2, dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.out_proj = nn.Linear(hidden_dim, pse_dim)

    def forward(self, data, return_hidden: bool = False):
        pe = _random_walk_pe(data.edge_index, data.num_nodes, self.rw_steps)
        h = self.rw_proj(pe)
        h = self.transformer(h.unsqueeze(0)).squeeze(0)
        pse = self.out_proj(h)
        if return_hidden:
            return pse, h
        return pse
