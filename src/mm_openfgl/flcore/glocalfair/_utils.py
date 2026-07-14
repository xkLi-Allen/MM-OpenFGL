import math
import numpy as np
import torch


def gini_coefficient_from_params(named_params, eps=1e-12):
    tensors = []
    for _, param in named_params:
        if param is None:
            continue
        tensors.append(param.detach().reshape(-1))
    if not tensors:
        return 0.0
    weights = torch.cat(tensors, dim=0).abs().to(torch.float32)
    weights = weights + eps
    if weights.numel() == 0:
        return 0.0
    sorted_weights, _ = torch.sort(weights)
    n = sorted_weights.numel()
    index = torch.arange(1, n + 1, device=sorted_weights.device, dtype=sorted_weights.dtype)
    gini = torch.sum((2 * index - n - 1) * sorted_weights) / (n * torch.sum(sorted_weights))
    gini = gini.item()
    if math.isnan(gini) or gini < 0.0:
        return 0.0
    return gini


def kmeans_1d(values, k, iters=10, seed=42):
    if len(values) == 0:
        return []
    if k <= 1 or len(values) == 1:
        return [list(range(len(values)))]
    k = min(k, len(values))
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=np.float64)
    centers = np.quantile(values, np.linspace(0.0, 1.0, k))
    for _ in range(iters):
        distances = np.abs(values[:, None] - centers[None, :])
        labels = np.argmin(distances, axis=1)
        new_centers = centers.copy()
        for idx in range(k):
            cluster_vals = values[labels == idx]
            if cluster_vals.size == 0:
                new_centers[idx] = rng.choice(values)
            else:
                new_centers[idx] = cluster_vals.mean()
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    clusters = [[] for _ in range(k)]
    for i, label in enumerate(labels):
        clusters[int(label)].append(i)
    clusters = [c for c in clusters if len(c) > 0]
    return clusters
