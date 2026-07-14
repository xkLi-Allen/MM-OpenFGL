import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv


class GraphTransformer(nn.Module):
    def __init__(self, input_dim, hid_dim, output_dim, num_layers=2, dropout=0.5, heads=4):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        if hid_dim % max(heads, 1) != 0:
            heads = 1
        self.heads = heads
        out_per_head = hid_dim // heads

        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.layers.append(TransformerConv(input_dim, out_per_head, heads=heads, dropout=dropout, concat=True))
        self.norms.append(nn.LayerNorm(hid_dim))

        for _ in range(num_layers - 1):
            self.layers.append(TransformerConv(hid_dim, out_per_head, heads=heads, dropout=dropout, concat=True))
            self.norms.append(nn.LayerNorm(hid_dim))

        self.classifier = nn.Linear(hid_dim, output_dim)
        self.vision_head = nn.Linear(hid_dim, hid_dim)
        self.text_head = nn.Linear(hid_dim, hid_dim)

    def forward(self, data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = getattr(data, "edge_attr", None)

        for layer, norm in zip(self.layers, self.norms):
            if edge_attr is None:
                x = layer(x, edge_index)
            else:
                x = layer(x, edge_index, edge_attr)
            x = F.relu(x)
            x = norm(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        logits = self.classifier(x)
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)
        return logits, x, x_vision, x_text

    def reset_parameters(self):
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()
        self.classifier.reset_parameters()
        self.vision_head.reset_parameters()
        self.text_head.reset_parameters()
