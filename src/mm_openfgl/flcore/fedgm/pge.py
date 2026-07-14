import torch
import torch.nn as nn
import torch.nn.functional as F
from .utils import normalize_adj_tensor

class PGE(nn.Module):
    def __init__(self, nfeat: int, nnodes: int, device: torch.device, args=None):
        super(PGE, self).__init__()
        self.nfeat = nfeat
        self.nnodes = nnodes
        self.device = device
        self.args = args
        # reasonable defaults for adjacency normalization
        self.sparse_output = False
        self.norm_type = "sym"

        self.encoder = nn.Sequential(
            nn.Linear(nfeat, nfeat // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(nfeat // 2, nfeat // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(nfeat // 4, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        adj = torch.mm(h, h.t())
        adj = F.relu(adj)
        adj = normalize_adj_tensor(adj, sparse=self.sparse_output, norm_type=self.norm_type)
        adj = adj + torch.eye(adj.size(0)).to(self.device)
        return adj

    def inference(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            adj = self.forward(x)
        self.train()
        return adj

    def reset_parameters(self):
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)