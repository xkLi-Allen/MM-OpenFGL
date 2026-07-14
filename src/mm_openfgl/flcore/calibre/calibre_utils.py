import torch
import torch.nn.functional as F


def kmeans_clustering(x, n_clusters=10, num_iters=10):
    """Simple k-means clustering using torch.

    Args:
        x (torch.Tensor): Input tensor with shape [N, D].
        n_clusters (int): Number of clusters.
        num_iters (int): Number of iterations.

    Returns:
        tuple[torch.Tensor, torch.Tensor]: (labels, centers)
    """
    if x.ndim != 2:
        raise ValueError("Input to kmeans_clustering must be 2D [N, D].")

    num_samples = x.shape[0]
    if num_samples == 0:
        return torch.empty(0, dtype=torch.long, device=x.device), torch.empty(
            (0, x.shape[1]), device=x.device
        )

    n_clusters = int(min(n_clusters, num_samples))
    indices = torch.randperm(num_samples, device=x.device)[:n_clusters]
    centers = x[indices].clone()

    for _ in range(int(num_iters)):
        distances = torch.cdist(x, centers)
        labels = torch.argmin(distances, dim=1)

        new_centers = []
        for k in range(n_clusters):
            mask = labels == k
            if mask.any():
                new_centers.append(x[mask].mean(0))
            else:
                new_centers.append(centers[k])
        centers = torch.stack(new_centers, dim=0)

    return labels, centers


def compute_divergence_rate(encodings, n_clusters=10, num_iters=10):
    """Compute Calibre divergence rate as average cluster dispersion."""
    if encodings is None or encodings.numel() == 0:
        return torch.tensor(0.0, device=encodings.device if encodings is not None else None)

    labels, centers = kmeans_clustering(encodings, n_clusters=n_clusters, num_iters=num_iters)
    if labels.numel() == 0:
        return torch.tensor(0.0, device=encodings.device)

    unique_labels = torch.unique(labels)
    cluster_divergence = []
    for cluster_id in unique_labels:
        mask = labels == cluster_id
        cluster_elems = encodings[mask]
        if cluster_elems.numel() == 0:
            continue
        center = centers[cluster_id]
        distance = torch.norm(cluster_elems - center, dim=1)
        cluster_divergence.append(distance.mean())

    if len(cluster_divergence) == 0:
        return torch.tensor(0.0, device=encodings.device)
    return torch.stack(cluster_divergence).mean()


def ntxent_loss(z1, z2, temperature=0.5):
    """Compute the NT-Xent loss between two views."""
    if z1.ndim != 2 or z2.ndim != 2:
        raise ValueError("Inputs to ntxent_loss must be 2D tensors.")

    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)

    batch_size = z1.shape[0]
    if batch_size == 0:
        return torch.tensor(0.0, device=z1.device)

    representations = torch.cat([z1, z2], dim=0)
    sim = torch.mm(representations, representations.t()) / temperature
    mask = torch.eye(2 * batch_size, device=z1.device, dtype=torch.bool)
    sim = sim.masked_fill(mask, float("-inf"))

    positives = torch.cat([
        torch.diag(sim, batch_size),
        torch.diag(sim, -batch_size),
    ], dim=0)

    numerator = positives
    denominator = torch.logsumexp(sim, dim=1)
    loss = -numerator + denominator
    return loss.mean()


def prototype_regularizers(encodings, projections, n_clusters=10, temperature=0.5, num_iters=10):
    """Compute simplified Calibre prototype regularizers (Lp, Ln)."""
    enc_a, enc_b = encodings
    proj_a, proj_b = projections

    if enc_a.shape[0] == 0 or enc_b.shape[0] == 0:
        zero = torch.tensor(0.0, device=enc_a.device)
        return zero, zero

    full_enc = torch.cat([enc_a, enc_b], dim=0)
    labels, _ = kmeans_clustering(full_enc, n_clusters=n_clusters, num_iters=num_iters)
    if labels.numel() == 0:
        zero = torch.tensor(0.0, device=enc_a.device)
        return zero, zero

    batch_size = enc_a.shape[0]
    labels_a, labels_b = torch.split(labels, batch_size)

    valid_classes = []
    prot_a_list = []
    prot_b_list = []

    for class_id in torch.unique(labels):
        mask_a = labels_a == class_id
        mask_b = labels_b == class_id
        if mask_a.any() and mask_b.any():
            valid_classes.append(int(class_id.item()))
            prot_a_list.append(proj_a[mask_a].mean(0))
            prot_b_list.append(proj_b[mask_b].mean(0))

    if len(valid_classes) == 0:
        zero = torch.tensor(0.0, device=enc_a.device)
        return zero, zero

    prototypes_a = torch.stack(prot_a_list, dim=0)
    prototypes_b = torch.stack(prot_b_list, dim=0)
    l_p = ntxent_loss(prototypes_a, prototypes_b, temperature=temperature)

    # Prototype-based meta regularizer (Ln): classify view B by prototype similarity
    prototypes_a = F.normalize(prototypes_a, dim=1)
    proj_b = F.normalize(proj_b, dim=1)

    # Remap labels_b to valid class indices
    valid_classes_tensor = torch.tensor(valid_classes, device=labels_b.device)
    remapped = torch.full_like(labels_b, fill_value=-1)
    for new_idx, class_id in enumerate(valid_classes_tensor):
        remapped[labels_b == class_id] = new_idx

    valid_mask = remapped >= 0
    if valid_mask.any():
        logits = proj_b[valid_mask] @ prototypes_a.t() / temperature
        l_n = F.cross_entropy(logits, remapped[valid_mask])
    else:
        l_n = torch.tensor(0.0, device=enc_a.device)

    return l_p, l_n