import torch
import torch.nn as nn
import torch.nn.functional as F


def build_mlp(in_dim, hidden_dim, num_layers, dropout):
    layers = []
    if num_layers <= 1:
        layers.append(nn.Linear(in_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
        return nn.Sequential(*layers)
    layers.append(nn.Linear(in_dim, hidden_dim))
    layers.append(nn.ReLU())
    layers.append(nn.Dropout(dropout))
    for _ in range(num_layers - 1):
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class MultiHeadHyperNetwork(nn.Module):
    """
    Shared feature extractor + multiple heads. Each head maps a client embedding
    vector to an output chunk of parameters with fixed length.
    """

    def __init__(self, emb_dim, hidden_dim, out_dim, num_layers=3, dropout=0.1):
        super().__init__()
        self.out_dim = out_dim
        self.extractor = build_mlp(emb_dim, hidden_dim, num_layers, dropout)
        self.heads = nn.ModuleDict()
        self.head_dropout = dropout

    def _build_head(self, hidden_dim):
        return nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(self.head_dropout),
            nn.Linear(hidden_dim, self.out_dim),
        )

    def get_head(self, head_key):
        if head_key not in self.heads:
            hidden_dim = self.extractor[0].out_features
            head = self._build_head(hidden_dim)
            head = head.to(self.extractor[0].weight.device)
            self.heads[head_key] = head
        return self.heads[head_key]

    def forward(self, embeddings, head_key):
        h = self.extractor(embeddings)
        head = self.get_head(head_key)
        return head(h)
