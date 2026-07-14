import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import coalesce


def get_graphless_clients(args, message_pool, config):
    if "fedgls_graphless_clients" in message_pool:
        return message_pool["fedgls_graphless_clients"]

    if config.get("graphless_clients") is not None:
        graphless_clients = list(config["graphless_clients"])
    else:
        rng = random.Random(getattr(args, "seed", 0))
        num_graphless = int(round(args.num_clients * config.get("graphless_ratio", 0.5)))
        num_graphless = max(1, min(args.num_clients - 1, num_graphless))
        graphless_clients = sorted(rng.sample(list(range(args.num_clients)), num_graphless))

    message_pool["fedgls_graphless_clients"] = graphless_clients
    return graphless_clients


def set_requires_grad(module, requires_grad):
    for param in module.parameters():
        param.requires_grad = requires_grad


class FeatureEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5):
        super().__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        self.proj = nn.Linear(hidden_dim, output_dim)
        self.dropout = dropout

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.proj(x)


class GraphLearner(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.5, k=8, symmetric=True, self_loop=False):
        super().__init__()
        self.encoder = FeatureEncoder(input_dim, hidden_dim, output_dim, num_layers=num_layers, dropout=dropout)
        self.k = k
        self.symmetric = symmetric
        self.self_loop = self_loop

    def forward(self, x, return_rep=False):
        rep = self.encoder(x)
        edge_index, edge_weight = build_knn_graph(rep, k=self.k, symmetric=self.symmetric, self_loop=self.self_loop)
        if return_rep:
            return edge_index, edge_weight, rep
        return edge_index, edge_weight


def build_knn_graph(emb, k=8, symmetric=True, self_loop=False):
    n = emb.size(0)
    emb = F.normalize(emb, dim=1)
    sim = torch.matmul(emb, emb.t())

    if not self_loop:
        sim = sim - torch.eye(n, device=emb.device) * 1e9

    topk = torch.topk(sim, k=min(k, max(1, n - 1)), dim=1)
    rows = torch.arange(n, device=emb.device).repeat_interleave(topk.indices.size(1))
    cols = topk.indices.reshape(-1)
    weights = topk.values.reshape(-1)

    edge_index = torch.stack([rows, cols], dim=0)
    edge_weight = F.relu(weights)

    if symmetric:
        rev_edge_index = torch.stack([edge_index[1], edge_index[0]], dim=0)
        rev_edge_weight = edge_weight.clone()
        edge_index = torch.cat([edge_index, rev_edge_index], dim=1)
        edge_weight = torch.cat([edge_weight, rev_edge_weight], dim=0)

    edge_index, edge_weight = coalesce(edge_index, edge_weight, num_nodes=n, reduce="mean")

    if self_loop:
        self_loop_index = torch.arange(n, device=emb.device)
        self_loop_edge = torch.stack([self_loop_index, self_loop_index], dim=0)
        self_loop_weight = torch.ones(n, device=emb.device)
        edge_index = torch.cat([edge_index, self_loop_edge], dim=1)
        edge_weight = torch.cat([edge_weight, self_loop_weight], dim=0)
        edge_index, edge_weight = coalesce(edge_index, edge_weight, num_nodes=n, reduce="mean")

    return edge_index, edge_weight


def contrastive_loss(z, h, temperature=0.2, eps=1e-8):
    z = F.normalize(z, dim=1)
    h = F.normalize(h, dim=1)

    sim_zh = torch.matmul(z, h.t()) / temperature
    sim_zz = torch.matmul(z, z.t()) / temperature

    exp_zh = torch.exp(sim_zh)
    exp_zz = torch.exp(sim_zz)

    n = z.size(0)
    mask = 1.0 - torch.eye(n, device=z.device)

    numerator = torch.diag(exp_zh)
    denominator = (exp_zh * mask).sum(dim=1) + (exp_zz * mask).sum(dim=1)

    loss = -torch.log((numerator + eps) / (denominator + eps))
    return loss.mean()


def kd_kl_divergence(logits_teacher, logits_student, temperature=1.0):
    teacher_prob = F.softmax(logits_teacher / temperature, dim=1)
    student_log_prob = F.log_softmax(logits_student / temperature, dim=1)
    return F.kl_div(student_log_prob, teacher_prob, reduction="batchmean") * (temperature ** 2)
