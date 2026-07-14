import torch
from mm_openfgl.flcore.base import BaseServer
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


class FlascServer(BaseServer):
    """
    FLASC server: sparse download mask + sparse upload aggregation.
    Adapted to generic graph models with masked parameter updates.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FlascServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self._server_mask = None

    def _build_server_mask(self, round_id):
        dl_density = _get_decay_density(
            get_param(self.args, "flasc_dl_density"),
            get_param(self.args, "flasc_dl_density_decay"),
            round_id,
            get_param(self.args, "flasc_decay_freq"),
        )
        dl_density = max(min(dl_density, 1.0), 0.0)
        if dl_density >= 1.0:
            return None

        scope = get_param(self.args, "flasc_param_scope")
        named_params = [(n, p) for n, p in self.task.model.named_parameters() if p.requires_grad]
        target_params = _select_param_items(named_params, scope)

        if len(target_params) == 0:
            return None

        flat = torch.cat([p.data.flatten().abs() for _, p in target_params])
        mask_flat = _get_topk_mask(flat, dl_density)
        mask = {}
        curr = 0
        for name, param in target_params:
            numel = param.numel()
            mask[name] = mask_flat[curr:curr + numel].reshape(param.shape)
            curr += numel
        return mask

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]
        num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in sampled_clients])

        scope = get_param(self.args, "flasc_param_scope")
        named_params = [(n, p) for n, p in self.task.model.named_parameters() if p.requires_grad]
        target_params = _select_param_items(named_params, scope)

        aggregate_delta = None
        for client_id in sampled_clients:
            client_msg = self.message_pool[f"client_{client_id}"]
            weight = client_msg["num_samples"] / num_tot_samples
            deltas = client_msg["delta"]
            if aggregate_delta is None:
                aggregate_delta = {n: weight * deltas.get(n, torch.zeros_like(p.data)) for n, p in target_params}
            else:
                for n, p in target_params:
                    aggregate_delta[n] += weight * deltas.get(n, torch.zeros_like(p.data))

        if aggregate_delta is None:
            return

        noise_multiplier = float(get_param(self.args, "flasc_noise_multiplier"))
        l2_clip_norm = float(get_param(self.args, "flasc_l2_clip_norm"))

        if l2_clip_norm > 0:
            for n in aggregate_delta:
                aggregate_delta[n] = aggregate_delta[n] / l2_clip_norm

        if noise_multiplier > 0:
            for n, delta in aggregate_delta.items():
                aggregate_delta[n] = delta + noise_multiplier * torch.randn_like(delta)

        with torch.no_grad():
            for n, p in target_params:
                if n in aggregate_delta:
                    p.data = p.data - aggregate_delta[n]

    def send_message(self):
        round_id = int(self.message_pool.get("round", 0))
        self._server_mask = self._build_server_mask(round_id)
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters()),
            "mask": self._server_mask,
        }
