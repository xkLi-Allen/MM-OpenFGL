import random
import torch
from mm_openfgl.flcore.fedilora.fedilora_config import get_param


def is_lora_a(name: str) -> bool:
    return "lora_A" in name or "lora_embedding_A" in name


def is_lora_b(name: str) -> bool:
    return "lora_B" in name or "lora_embedding_B" in name


def infer_global_rank(named_params):
    for name, param in named_params:
        if is_lora_a(name) and param.dim() >= 2:
            return int(param.shape[0])
        if is_lora_b(name) and param.dim() >= 2:
            return int(param.shape[1])
    return None


def get_client_rank(args, client_id, global_rank):
    if global_rank is None:
        return None
    rank_mode = get_param(args, "fedilora_rank_mode")
    if rank_mode == "uniform":
        return int(global_rank)

    ranks = get_param(args, "fedilora_client_ranks")
    if ranks is not None:
        if isinstance(ranks, (list, tuple)):
            return int(ranks[client_id % len(ranks)])
        return int(ranks)

    min_rank = int(get_param(args, "fedilora_min_rank"))
    max_rank = int(get_param(args, "fedilora_max_rank"))
    max_rank = min(max_rank, int(global_rank))
    min_rank = min(min_rank, max_rank)

    rng = random.Random(int(get_param(args, "fedilora_rank_seed")) + int(client_id))
    return int(rng.randint(min_rank, max_rank))


def build_rank_mask(param, rank, is_a):
    if rank is None:
        return None
    if param.dim() < 2:
        return None
    if is_a:
        r_global = int(param.shape[0])
        keep = min(int(rank), r_global)
        mask = torch.zeros((r_global, 1), device=param.device, dtype=param.dtype)
        if keep > 0:
            mask[:keep, 0] = 1.0
        return mask
    r_global = int(param.shape[1])
    keep = min(int(rank), r_global)
    mask = torch.zeros((1, r_global), device=param.device, dtype=param.dtype)
    if keep > 0:
        mask[0, :keep] = 1.0
    return mask


def apply_rank_mask(param, rank, is_a):
    mask = build_rank_mask(param, rank, is_a)
    if mask is None:
        return
    param.data.mul_(mask)


def cosine_similarity(a, b, eps=1e-8):
    if a.numel() == 0 or b.numel() == 0:
        return torch.tensor(0.0, device=a.device if a.numel() > 0 else b.device)
    flat_a = a.reshape(-1)
    flat_b = b.reshape(-1)
    denom = torch.linalg.vector_norm(flat_a) * torch.linalg.vector_norm(flat_b)
    denom = denom + eps
    return torch.dot(flat_a, flat_b) / denom
