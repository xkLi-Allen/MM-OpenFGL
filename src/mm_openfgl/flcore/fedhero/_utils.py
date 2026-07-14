import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_adj
from mm_openfgl.flcore.fedhero.fedhero_config import config


EPS = 1e-12


def resolve_config(args):
    cfg = dict(config)
    for key in cfg.keys():
        arg_key = f"fedhero_{key}"
        if hasattr(args, arg_key):
            cfg[key] = getattr(args, arg_key)
    return cfg


def normalize_embeddings(x):
    return x / (x.norm(p=2, dim=-1, keepdim=True) + EPS)


def build_similarity(z, sim_metric="cos"):
    if sim_metric == "cos":
        z = normalize_embeddings(z)
    sim = torch.mm(z, z.t())
    return sim


def topk_adj(sim, k):
    if k is None or k <= 0:
        return sim
    k = min(k, sim.size(1))
    values, indices = sim.topk(k=k, dim=-1)
    mask = torch.zeros_like(sim)
    mask.scatter_(1, indices, 1.0)
    return sim * mask


def dense_adj_from_edge_index(edge_index, num_nodes, device=None):
    dense = to_dense_adj(edge_index=edge_index, max_num_nodes=num_nodes)
    dense = dense.squeeze(0)
    if device is not None:
        dense = dense.to(device)
    return dense


def graph_loss(adj, features, smoothness_ratio, sparsity_ratio):
    if adj.numel() == 0:
        return adj.new_tensor(0.0)
    deg = torch.sum(adj, dim=-1)
    L = torch.diag(deg) - adj
    smoothness = torch.trace(features.t().mm(L).mm(features)) / (adj.numel() + EPS)
    sparsity = torch.sum(adj ** 2) / (adj.numel() + EPS)
    return smoothness_ratio * smoothness + sparsity_ratio * sparsity
