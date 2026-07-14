import torch
from typing import Optional
from torch_geometric.data import Data
import torch.nn.functional as F


def dense_adj_to_edge_index(adj: torch.Tensor) -> torch.Tensor:
    idx = adj.nonzero(as_tuple=False).t()
    return idx


def model_forward_logits_with_adj(
    model,
    x: torch.Tensor,
    adj: torch.Tensor,
    v_dim: Optional[int] = None,
    t_dim: Optional[int] = None,
    max_edges_per_node: Optional[int] = None,
    **_: dict,
) -> torch.Tensor:
    """Adapt (x, adj) tensors to the Data object expected by backbone models.

    Some multimodal backbones (e.g., MGAT/MMGCN) require `v_dim`/`t_dim` on the
    input `Data` to split modality features. This helper now attaches those
    attributes when provided, and falls back to model hints if available.
    Returns log-probabilities (log_softmax) over classes.
    """
    # optionally sparsify extremely dense adjacencies to avoid OOM
    if hasattr(adj, "to_dense"):
        adj = adj.to_dense()

    if max_edges_per_node is not None and max_edges_per_node > 0 and adj.dim() == 2:
        num_nodes = adj.size(0)
        # only sparsify when graph is denser than the target budget
        if (adj != 0).sum().item() > max_edges_per_node * num_nodes:
            k = min(max_edges_per_node, adj.size(1))
            topk_vals, topk_idx = torch.topk(adj, k=k, dim=1)
            sparse_adj = torch.zeros_like(adj)
            sparse_adj.scatter_(1, topk_idx, topk_vals)
            adj = sparse_adj
            adj.fill_diagonal_(1.0)

    edge_index = dense_adj_to_edge_index(adj)
    data = Data(x=x, edge_index=edge_index)
    # precompute degree for normalization-sensitive backbones
    data.deg = adj.sum(dim=1)

    # attach modality dims when known so models can split features safely
    if v_dim is None:
        v_dim = getattr(model, "v_feat_dim", None)
    if t_dim is None:
        t_dim = getattr(model, "t_feat_dim", None)
    if v_dim is not None:
        data.v_dim = v_dim
    if t_dim is not None:
        data.t_dim = t_dim

    out = model(data)
    # most models return (logits, embedding, *_). Handle both tuple and tensor.
    logits = out[0] if isinstance(out, (tuple, list)) else out
    return F.log_softmax(logits, dim=-1)
