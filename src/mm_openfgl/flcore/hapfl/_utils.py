import copy
import math
import torch
import torch.nn.functional as F
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model


def build_scaled_model(task, args, rate, device, client_id=None):
    if not hasattr(task, "num_feats") or not hasattr(task, "num_global_classes"):
        return None
    hid_dim = max(1, int(args.hid_dim * rate))
    temp_args = copy.deepcopy(args)
    temp_args.hid_dim = hid_dim
    model = load_node_edge_level_default_model(
        temp_args,
        input_dim=task.num_feats,
        output_dim=task.num_global_classes,
        v_feat_dim=task.data.v_dim,
        t_feat_dim=task.data.t_dim,
        device=device,
        num_nodes=task.num_samples,
        client_id=client_id,
    )
    return model


def safe_load_state(target_model, source_state):
    if target_model is None or source_state is None:
        return
    target_state = target_model.state_dict()
    for name, tensor in source_state.items():
        if name in target_state and target_state[name].shape == tensor.shape:
            target_state[name] = tensor.to(target_state[name].device, dtype=target_state[name].dtype)
    target_model.load_state_dict(target_state, strict=False)


def detach_state_dict(model):
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def compute_label_entropy(data, mask=None):
    if data is None or not hasattr(data, "y"):
        return 0.0
    y = data.y
    if mask is not None:
        y = y[mask]
    if y.numel() == 0:
        return 0.0
    labels, counts = torch.unique(y, return_counts=True)
    probs = counts.float() / counts.sum()
    entropy = -(probs * torch.log2(probs + 1e-12)).sum().item()
    return float(entropy)


def softmax_weights(values, device):
    if len(values) == 0:
        return []
    vals = torch.tensor(values, dtype=torch.float32, device=device)
    weights = F.softmax(vals, dim=0).detach().cpu().tolist()
    return weights


def weighted_average_state_dict(state_dicts, weights, device):
    if not state_dicts:
        return None
    ref = state_dicts[0]
    new_state = {}
    for name, tensor in ref.items():
        acc = None
        for w, sd in zip(weights, state_dicts):
            if name not in sd or sd[name].shape != tensor.shape:
                continue
            update = sd[name].to(device)
            if acc is None:
                acc = w * update
            else:
                acc = acc + w * update
        if acc is not None:
            new_state[name] = acc
        else:
            new_state[name] = tensor.to(device)
    return new_state


def normalize_times(times):
    valid = [t for t in times if t is not None and t > 0]
    if not valid:
        return [1.0 for _ in times]
    min_t = min(valid)
    return [float(t) / (min_t + 1e-12) if t is not None else 1.0 for t in times]


def allocate_epochs_from_sigma(sigmas, total_epochs, min_epochs=1):
    k = len(sigmas)
    if k == 0:
        return []
    total_epochs = max(int(total_epochs), k * min_epochs)
    raw = [max(min_epochs, int(math.floor(s * total_epochs))) for s in sigmas]
    current = sum(raw)
    if current < total_epochs:
        # distribute remaining to highest sigma
        order = sorted(range(k), key=lambda i: sigmas[i], reverse=True)
        idx = 0
        while current < total_epochs:
            raw[order[idx % k]] += 1
            current += 1
            idx += 1
    elif current > total_epochs:
        # remove excess from lowest sigma
        order = sorted(range(k), key=lambda i: sigmas[i])
        idx = 0
        while current > total_epochs and any(r > min_epochs for r in raw):
            i = order[idx % k]
            if raw[i] > min_epochs:
                raw[i] -= 1
                current -= 1
            idx += 1
    return raw
