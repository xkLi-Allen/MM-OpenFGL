from collections import OrderedDict
import torch


def flatten_named_params(named_params, device=None):
    flats = []
    for _, param in named_params:
        flats.append(param.detach().reshape(-1))
    if not flats:
        flat = torch.zeros(0)
    else:
        flat = torch.cat(flats, dim=0)
    if device is not None:
        flat = flat.to(device)
    return flat


def build_param_metadata(named_params):
    metadata = []
    for name, param in named_params:
        metadata.append((name, param.shape, param.numel()))
    return metadata


def apply_flat_to_named_params(named_params, flat_params):
    pointer = 0
    for _, param in named_params:
        numel = param.numel()
        if pointer + numel > flat_params.numel():
            break
        chunk = flat_params[pointer:pointer + numel].view_as(param)
        param.data.copy_(chunk)
        pointer += numel


def unflatten_to_state_dict(flat_params, param_metadata, device=None):
    state = OrderedDict()
    pointer = 0
    for name, shape, numel in param_metadata:
        if pointer + numel > flat_params.numel():
            break
        chunk = flat_params[pointer:pointer + numel].view(shape)
        if device is not None:
            chunk = chunk.to(device)
        state[name] = chunk
        pointer += numel
    return state
