import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from torch_geometric.utils import add_self_loops


def _build_norm_adj(edge_index: torch.Tensor, num_nodes: int, device: torch.device) -> torch.Tensor:
    edge_index = edge_index.to(device)
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    row, col = edge_index
    deg = torch.bincount(row, minlength=num_nodes).float().to(device)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
    values = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return torch.sparse_coo_tensor(edge_index, values, (num_nodes, num_nodes))


def aggregate_k_hop_features(edge_index: torch.Tensor, x: torch.Tensor, k: int) -> torch.Tensor:
    if k <= 0:
        return x
    num_nodes = x.size(0)
    device = x.device
    adj = _build_norm_adj(edge_index, num_nodes, device)
    out = x
    cur = x
    for _ in range(k):
        cur = torch.sparse.mm(adj, cur)
        out = out + cur
    return out / float(k + 1)


class RAGraphPromptEncoder(nn.Module):
    def __init__(self, input_dim: int, hid_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.layers.append(GCNConv(input_dim, hid_dim))
        for _ in range(max(num_layers - 1, 0)):
            self.layers.append(GCNConv(hid_dim, hid_dim))

    def forward(self, data) -> torch.Tensor:
        x = data.x
        edge_index = data.edge_index
        for layer in self.layers:
            x = layer(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def inference(self, data) -> torch.Tensor:
        return self.forward(data)


class RAGraphProjector(nn.Module):
    def __init__(self, hid_dim: int, proj_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid_dim, proj_dim),
            nn.ReLU(),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class RAGraphToyGraphBase:
    def __init__(
        self,
        num_class: int,
        emb_size: int,
        query_graph_hop: int,
        retrieve_num: int,
        noise_retrieve_num: int,
        noise_std: float,
        max_resource_nodes: int,
        device: torch.device,
    ) -> None:
        self.retrieve_num = retrieve_num
        self.noise_retrieve_num = noise_retrieve_num
        self.noise_std = noise_std
        self.toy_graph_hop = max(query_graph_hop - 1, 0)
        self.num_class = num_class
        self.emb_size = emb_size
        self.device = device
        self.max_resource_nodes = max_resource_nodes

        self.resource_keys = torch.empty(0, emb_size, device=device)
        self.resource_values = torch.empty(0, emb_size, device=device)
        self.resource_labels = None

    def build_from_embeddings(
        self,
        embeddings: torch.Tensor,
        edge_index: torch.Tensor,
        labels: Optional[torch.Tensor],
        node_mask: Optional[torch.Tensor],
    ) -> None:
        if embeddings.numel() == 0:
            return

        keys = F.normalize(embeddings, p=2, dim=-1)
        values = aggregate_k_hop_features(edge_index, keys, self.toy_graph_hop)

        if node_mask is not None:
            node_mask = node_mask.bool()
            keys = keys[node_mask]
            values = values[node_mask]
            if labels is not None:
                labels = labels[node_mask]

        if keys.size(0) > self.max_resource_nodes:
            perm = torch.randperm(keys.size(0), device=keys.device)[: self.max_resource_nodes]
            keys = keys[perm]
            values = values[perm]
            if labels is not None:
                labels = labels[perm]

        self.resource_keys = keys.detach()
        self.resource_values = values.detach()
        if labels is not None:
            self.resource_labels = labels.detach()

    def retrieve(self, search_keys: torch.Tensor, add_noise: bool) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.resource_keys.numel() == 0:
            return None, None

        search = F.normalize(search_keys, p=2, dim=-1)
        sim = search @ self.resource_keys.t()
        topk_num = self.retrieve_num + (self.noise_retrieve_num if add_noise else 0)
        topk_num = min(topk_num, self.resource_keys.size(0))
        _, topk_idx = torch.topk(sim, topk_num, dim=-1)

        rag_emb = self.resource_values[topk_idx]
        rag_label = self.resource_labels[topk_idx] if self.resource_labels is not None else None

        if add_noise and rag_emb is not None and self.noise_std > 0:
            rag_emb = rag_emb + torch.randn_like(rag_emb) * self.noise_std

        return rag_emb, rag_label


class RAGraphRetriever:
    def __init__(
        self,
        preprompt: RAGraphPromptEncoder,
        num_class: int,
        emb_size: int,
        query_graph_hop: int,
        retrieve_num: int,
        noise_retrieve_num: int,
        noise_std: float,
        retrieve_weight: float,
        max_resource_nodes: int,
        device: torch.device,
    ) -> None:
        self.preprompt = preprompt
        self.retrieve_weight = retrieve_weight
        self.query_graph_hop = query_graph_hop
        self.device = device
        self.toy_graph = RAGraphToyGraphBase(
            num_class=num_class,
            emb_size=emb_size,
            query_graph_hop=query_graph_hop,
            retrieve_num=retrieve_num,
            noise_retrieve_num=noise_retrieve_num,
            noise_std=noise_std,
            max_resource_nodes=max_resource_nodes,
            device=device,
        )

    def build(self, data, train_mask: Optional[torch.Tensor], labels: Optional[torch.Tensor]) -> None:
        with torch.no_grad():
            embeddings = self.preprompt.inference(data)
        self.toy_graph.build_from_embeddings(embeddings, data.edge_index, labels, train_mask)

    def augment(self, data, add_noise: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        embeddings = self.preprompt.inference(data)
        query_emb = aggregate_k_hop_features(data.edge_index, embeddings, self.query_graph_hop)
        rag_emb, rag_label = self.toy_graph.retrieve(embeddings, add_noise)
        if rag_emb is None:
            return data.x, None
        rag_sum = rag_emb.sum(dim=1)
        rag_x = query_emb * (1.0 - self.retrieve_weight) + rag_sum * self.retrieve_weight
        rag_logits = rag_label.mean(dim=1) if rag_label is not None else None
        return rag_x, rag_logits


class RAGraphAdapter(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        retriever: RAGraphRetriever,
        label_weight: float,
        use_label_rag: bool,
        input_dim: int,
        feature_fuse_alpha: float,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.retriever = retriever
        self.label_weight = label_weight
        self.use_label_rag = use_label_rag
        self.feature_fuse_alpha = feature_fuse_alpha
        self.feature_proj = None
        if input_dim > 0:
            self.feature_proj = nn.Linear(retriever.preprompt.layers[-1].out_channels, input_dim)

    def forward(self, data):
        if hasattr(data, "clone"):
            local_data = data.clone()
        else:
            local_data = copy.deepcopy(data)

        rag_x, rag_logits = self.retriever.augment(local_data, add_noise=self.training)
        if self.feature_proj is not None and rag_x.size(-1) != local_data.x.size(-1):
            rag_x = self.feature_proj(rag_x)
        if self.feature_fuse_alpha < 1.0:
            local_data.x = local_data.x * (1.0 - self.feature_fuse_alpha) + rag_x * self.feature_fuse_alpha
        else:
            local_data.x = rag_x

        output = self.base_model(local_data)
        if not self.use_label_rag or rag_logits is None:
            return output

        if isinstance(output, (list, tuple)) and len(output) >= 4:
            logits = output[0]
            if logits.shape == rag_logits.shape:
                fused_logits = logits * (1.0 - self.label_weight) + rag_logits * self.label_weight
                return (fused_logits,) + tuple(output[1:])
        return output
