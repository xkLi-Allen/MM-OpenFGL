import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor
from typing import List, Dict, Optional

def is_sparse_tensor(tensor: torch.Tensor) -> bool:
    return isinstance(tensor, SparseTensor)

def normalize_adj_tensor(
    adj: torch.Tensor, 
    sparse: bool = False, 
    norm_type: str = "sym"
) -> torch.Tensor:
    if sparse:
        adj = adj.coalesce()
        row, col = adj.indices()
        val = adj.values()
        N = adj.size(0)

        if norm_type == "sym":
            deg = torch.sparse.sum(adj, dim=1).to_dense()
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
            val = val * deg_inv_sqrt[row] * deg_inv_sqrt[col]
        elif norm_type == "row":
            deg = torch.sparse.sum(adj, dim=1).to_dense()
            deg_inv = deg.pow(-1)
            deg_inv[deg_inv == float('inf')] = 0.0
            val = val * deg_inv[row]
        return SparseTensor(row=row, col=col, value=val, sparse_sizes=(N, N))
    else:
        if norm_type == "sym":
            deg = torch.sum(adj, dim=1)
            deg_inv_sqrt = deg.pow(-0.5)
            deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
            adj = deg_inv_sqrt.unsqueeze(1) * adj * deg_inv_sqrt.unsqueeze(0)
        elif norm_type == "row":
            deg = torch.sum(adj, dim=1)
            deg_inv = deg.pow(-1)
            deg_inv[deg_inv == float('inf')] = 0.0
            adj = deg_inv.unsqueeze(1) * adj
        return adj

def match_loss(
    gw_syn: List[torch.Tensor], 
    gw_real: List[torch.Tensor], 
    dis_metric: str = "mse", 
    device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    loss = torch.tensor(0.0).to(device)
    if dis_metric == "mse":
        for g_syn, g_real in zip(gw_syn, gw_real):
            loss += F.mse_loss(g_syn, g_real.to(device))
    elif dis_metric == "cos":
        for g_syn, g_real in zip(gw_syn, gw_real):
            g_syn = F.normalize(g_syn.flatten(), p=2, dim=0)
            g_real = F.normalize(g_real.flatten().to(device), p=2, dim=0)
            loss += 1 - torch.dot(g_syn, g_real)
    elif dis_metric == "l1":
        for g_syn, g_real in zip(gw_syn, gw_real):
            loss += F.l1_loss(g_syn, g_real.to(device))
    return loss

def regularization(
    adj: torch.Tensor, 
    label: torch.Tensor, 
    reg_type: str = "trace", 
    device: torch.device = torch.device("cuda")
) -> torch.Tensor:
    adj = adj.to(device)
    label = label.to(device)
    reg = torch.tensor(0.0).to(device)

    if reg_type == "trace":
        reg += torch.trace(adj @ adj) / (adj.size(0) ** 2)
    elif reg_type == "label":
        onehot = tensor2onehot(label)
        reg += (onehot.t() @ adj @ onehot).diag().mean() / (adj.size(0) ** 2)
    elif reg_type == "combo":
        reg += torch.trace(adj @ adj) / (adj.size(0) ** 2)
        onehot = tensor2onehot(label)
        reg += (onehot.t() @ adj @ onehot).diag().mean() / (adj.size(0) ** 2)
    return reg

def tensor2onehot(
    label: torch.Tensor, 
    num_classes: Optional[int] = None
) -> torch.Tensor:
    if num_classes is None:
        num_classes = label.max().item() + 1
    onehot = torch.zeros(label.size(0), num_classes).to(label.device)
    onehot.scatter_(1, label.unsqueeze(1), 1.0)
    return onehot

def compute_gradient(
    model: nn.Module, 
    x: torch.Tensor, 
    adj: torch.Tensor, 
    y: torch.Tensor, 
    loss_fn: nn.Module = nn.NLLLoss(),
    device: torch.device = torch.device("cuda")
) -> List[torch.Tensor]:
    model.train()
    pred = model(x, adj)
    loss = loss_fn(pred, y)
    grads = torch.autograd.grad(loss, model.parameters())
    return [g.detach().clone() for g in grads]

def sample_class_nodes(
    labels: torch.Tensor, 
    class_idx: int, 
    num_samples: int, 
    replace: bool = True
) -> torch.Tensor:
    class_nodes = torch.nonzero(labels == class_idx).squeeze()
    if class_nodes.numel() == 0:
        return torch.tensor([]).to(labels.device)
    if num_samples > class_nodes.numel() and replace:
        samples = class_nodes[torch.randint(0, class_nodes.numel(), (num_samples,))]
    else:
        samples = class_nodes[torch.randperm(class_nodes.numel())[:num_samples]]
    return samples