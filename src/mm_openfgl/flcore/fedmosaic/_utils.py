import torch
import torch.nn.functional as F


def cosine_similarity_matrix(vectors):
    stacked = torch.stack(vectors, dim=0)
    stacked = F.normalize(stacked, p=2, dim=1)
    return torch.mm(stacked, stacked.t())


def softmax_weights(similarity, temperature):
    scaled = similarity / max(temperature, 1e-6)
    return torch.softmax(scaled, dim=1)


def sanitize_gradient(grad, noise_scale, subsample_ratio):
    if grad is None:
        return None
    if noise_scale > 0:
        grad = grad + noise_scale * torch.randn_like(grad)
    if subsample_ratio >= 1.0:
        return grad
    numel = grad.numel()
    keep = max(1, int(numel * subsample_ratio))
    idx = torch.randperm(numel, device=grad.device)[:keep]
    mask = torch.zeros(numel, device=grad.device, dtype=grad.dtype)
    mask[idx] = 1.0
    return (grad.view(-1) * mask).view_as(grad)


def pad_or_project(grad, target_dim, seed):
    if grad is None:
        return None
    flat = grad.view(-1)
    if target_dim is None:
        return flat
    if flat.numel() == target_dim:
        return flat
    if flat.numel() < target_dim:
        pad = torch.zeros(target_dim - flat.numel(), device=flat.device, dtype=flat.dtype)
        return torch.cat([flat, pad], dim=0)
    gen = torch.Generator(device=flat.device)
    gen.manual_seed(seed)
    idx = torch.randperm(flat.numel(), generator=gen, device=flat.device)[:target_dim]
    return flat[idx]


def copy_named_params(target_named_params, source_named_params):
    target_dict = dict(target_named_params)
    for name, source_param in source_named_params:
        if name not in target_dict:
            continue
        target_param = target_dict[name]
        target_param.data.copy_(source_param.data)
