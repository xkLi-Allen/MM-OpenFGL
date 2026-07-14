import torch
import torch.nn as nn
import torch.nn.functional as F


class MGNet(nn.Module):
    """Multi-modal GCN-style network with unified adapter-like interface."""

    def __init__(
        self,
        v_feat_dim: int,
        t_feat_dim: int,
        num_nodes: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int,
        dropout: float,
        process: str = "none",
        view_pooling: str = "avg",
    ):
        super().__init__()
        self.v_feat_dim = v_feat_dim
        self.t_feat_dim = t_feat_dim
        self.num_nodes = num_nodes
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.process = process
        self.view_pooling = view_pooling

        self.v_weights = self._build_weights(v_feat_dim)
        self.t_weights = self._build_weights(t_feat_dim) if t_feat_dim > 0 else None

        fused_dim = hidden_dim * 2 if view_pooling == "concat" and v_feat_dim > 0 and t_feat_dim > 0 else hidden_dim
        self.fc1 = nn.Linear(fused_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

        if num_nodes > 0:
            self.id_embedding = nn.Parameter(
                nn.init.xavier_normal_(torch.empty(num_nodes, hidden_dim)))
        else:
            self.id_embedding = None

        self.reset_parameters()

    def _build_weights(self, in_dim: int) -> nn.ModuleList:
        layers = nn.ModuleList()
        last = in_dim
        for _ in range(self.num_layers):
            layers.append(nn.Linear(last, self.hidden_dim))
            last = self.hidden_dim
        return layers

    def named_parameters(self, prefix='', recurse=True):
        for name, param in super().named_parameters(prefix=prefix, recurse=recurse):
            if name != 'id_embedding':
                yield name, param

    def reset_parameters(self):
        for weights in (self.v_weights, self.t_weights):
            if weights is None:
                continue
            for layer in weights:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
        if hasattr(self.fc1, "reset_parameters"):
            self.fc1.reset_parameters()
        if hasattr(self.fc2, "reset_parameters"):
            self.fc2.reset_parameters()
        if hasattr(self.classifier, "reset_parameters"):
            self.classifier.reset_parameters()

    def feature_process(self, x: torch.Tensor) -> torch.Tensor:
        # Keep shapes compatible with node-level heads; avoid flattening.
        if self.process in ("none", None, "concat"):
            return x
        if self.process == "avg":
            return x.mean(dim=0, keepdim=True)
        if self.process == "max":
            return x.max(dim=0, keepdim=True)[0]
        return x

    def view_pooling_func(self, views):
        # views: list of tensors with shape [N, hidden_dim]
        if len(views) == 1:
            return views[0]
        if self.view_pooling == "avg":
            return torch.stack(views, dim=0).mean(dim=0)
        if self.view_pooling == "max":
            return torch.stack(views, dim=0).max(dim=0)[0]
        if self.view_pooling == "concat":
            return torch.cat(views, dim=-1)
        return torch.stack(views, dim=0).mean(dim=0)

    def _graph_convolution(self, adj: torch.Tensor, x: torch.Tensor, weights: nn.ModuleList) -> torch.Tensor:
        h = x
        for w in weights:
            h = F.dropout(h, self.dropout, training=self.training)
            h = w(h)
            h = torch.sparse.mm(adj, h) if adj.is_sparse else torch.matmul(adj, h)
            h = F.relu(h)
        return self.feature_process(h)

    def _build_adj(self, edge_index: torch.Tensor, num_nodes: int, device) -> torch.Tensor:
        values = torch.ones(edge_index.size(1), device=device)
        adj = torch.sparse_coo_tensor(edge_index, values, (num_nodes, num_nodes))
        return adj.coalesce()

    def forward(self, data, return_embs: bool = False):
        x, edge_index = data.x, data.edge_index
        num_nodes = x.size(0)
        device = x.device

        v_dim = getattr(data, "v_dim", self.v_feat_dim)
        t_dim = getattr(data, "t_dim", self.t_feat_dim)

        if v_dim > 0:
            x_v = x[:, :v_dim]
            x_t = x[:, v_dim: v_dim + t_dim] if t_dim > 0 else None
        else:
            x_v, x_t = None, x

        adj = self._build_adj(edge_index, num_nodes, device)

        node_emb = self.id_embedding[:num_nodes] if self.id_embedding is not None else None

        views = []
        v_rep_raw = t_rep_raw = None
        if x_v is not None:
            v_gc = self._graph_convolution(adj, x_v, self.v_weights)
            if node_emb is not None:
                v_gc = v_gc + node_emb
            v_rep_raw = self.fc2(v_gc)
            views.append(F.dropout(F.relu(v_rep_raw), p=self.dropout, training=self.training))
        if x_t is not None and self.t_weights is not None:
            t_gc = self._graph_convolution(adj, x_t, self.t_weights)
            if node_emb is not None:
                t_gc = t_gc + node_emb
            t_rep_raw = self.fc2(t_gc)
            views.append(F.dropout(F.relu(t_rep_raw), p=self.dropout, training=self.training))

        if not views:
            raise ValueError("MGNet requires at least one modality input")

        fused = self.view_pooling_func(views)
        representation = F.dropout(F.relu(self.fc1(fused)), p=self.dropout, training=self.training)

        if return_embs:
            return [representation, v_rep_raw, t_rep_raw]

        logits = self.classifier(representation)
        return logits, representation, v_rep_raw, t_rep_raw