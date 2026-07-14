import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.flasc.flasc_config import get_param


def _get_decay_density(init_density, decay, round_id, decay_freq):
    if decay_freq <= 0:
        return float(init_density)
    factor = decay ** (round_id // decay_freq)
    return float(init_density) * float(factor)


def _get_topk_mask(x, density):
    if density >= 1.0:
        return torch.ones_like(x, dtype=torch.bool)
    if density <= 0.0:
        return torch.zeros_like(x, dtype=torch.bool)
    k = max(int(x.numel() * density), 1)
    _, keep_idx = torch.topk(x, k=k)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[keep_idx] = True
    return mask


def _select_param_items(named_params, scope):
    selected = []
    if scope == "lora":
        selected = [(n, p) for n, p in named_params if "lora" in n]
        if len(selected) == 0:
            selected = [(n, p) for n, p in named_params]
    else:
        selected = [(n, p) for n, p in named_params]
    return selected


class FlascClient(BaseClient):
    """
    FLASC client: sparse communication with optional DP clipping/noise.
    Adapted to generic graph models by masking trainable parameters.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FlascClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self._server_params = None
        self._server_mask = None
        self._grad_hook_handles = []

    def _register_grad_mask(self, mask_dict):
        if not mask_dict:
            return
        for name, param in self.task.model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in mask_dict:
                continue
            mask = mask_dict[name]
            self._grad_hook_handles.append(param.register_hook(lambda grad, m=mask: grad * m))

    def _clear_grad_hooks(self):
        for h in self._grad_hook_handles:
            h.remove()
        self._grad_hook_handles = []

    def execute(self):
        server_msg = self.message_pool["server"]
        server_weights = server_msg["weight"]
        self._server_mask = server_msg.get("mask", None)

        with torch.no_grad():
            self._server_params = {name: param.data.clone() for name, param in server_weights}
            for name, local_param in self.task.model.named_parameters():
                if name in self._server_params:
                    local_param.data.copy_(self._server_params[name])
                    if self._server_mask is not None and name in self._server_mask:
                        local_param.data.mul_(self._server_mask[name])

        if get_param(self.args, "flasc_client_freeze") and self._server_mask is not None:
            self._register_grad_mask(self._server_mask)

        self.task.train()

        self._clear_grad_hooks()

    def send_message(self):
        round_id = int(self.message_pool.get("round", 0))
        ul_density = _get_decay_density(
            get_param(self.args, "flasc_ul_density"),
            get_param(self.args, "flasc_ul_density_decay"),
            round_id,
            get_param(self.args, "flasc_decay_freq"),
        )
        ul_density = max(min(ul_density, 1.0), 0.0)

        scope = get_param(self.args, "flasc_param_scope")
        named_params = [(n, p) for n, p in self.task.model.named_parameters() if p.requires_grad]
        target_params = _select_param_items(named_params, scope)

        server_mask = self._server_mask or {}
        deltas = {}
        flat_list = []
        flat_names = []
        with torch.no_grad():
            for name, local_param in target_params:
                server_param = self._server_params.get(name, local_param.data)
                if name in server_mask:
                    server_param = server_param * server_mask[name]
                delta = server_param - local_param.data
                deltas[name] = delta
                flat_list.append(delta.flatten())
                flat_names.append(name)

        if len(flat_list) == 0:
            self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "delta": {},
            }
            return

        flat = torch.cat(flat_list)

        if ul_density < 1.0:
            mask_flat = _get_topk_mask(flat.abs(), ul_density)
            curr = 0
            for name in flat_names:
                delta = deltas[name]
                numel = delta.numel()
                deltas[name] = delta * mask_flat[curr:curr + numel].reshape(delta.shape)
                curr += numel

        l2_clip_norm = float(get_param(self.args, "flasc_l2_clip_norm"))
        if l2_clip_norm > 0:
            full_delta = torch.cat([d.flatten() for d in deltas.values()])
            delta_norm = torch.linalg.vector_norm(full_delta).item()
            divisor = max(delta_norm / l2_clip_norm, 1.0)
            for name in deltas:
                deltas[name] = deltas[name] / divisor

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "delta": deltas,
        }
