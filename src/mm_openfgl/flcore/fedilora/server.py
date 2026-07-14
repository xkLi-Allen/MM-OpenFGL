import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedilora.fedilora_config import get_param
from mm_openfgl.flcore.fedilora._utils import is_lora_a, is_lora_b


def _aggregate_lora_param(param_list, weights, ranks, is_a, device):
    if not param_list:
        return None
    base = param_list[0]
    if base.dim() < 2:
        return None

    r_global = int(base.shape[0] if is_a else base.shape[1])
    num_clients = len(param_list)
    mask = torch.zeros((num_clients, r_global), device=device, dtype=base.dtype)
    for idx, rank in enumerate(ranks):
        if rank is None:
            keep = r_global
        else:
            keep = min(int(rank), r_global)
        if keep > 0:
            mask[idx, :keep] = 1.0

    weighted = weights.view(-1, 1) * mask
    denom = weighted.sum(dim=0)
    denom_safe = torch.where(denom > 0, denom, torch.ones_like(denom))
    norm_weights = weighted / denom_safe

    agg = torch.zeros_like(base)
    for idx, param in enumerate(param_list):
        if is_a:
            agg.add_(param * norm_weights[idx].view(-1, 1))
        else:
            agg.add_(param * norm_weights[idx].view(1, -1))
    return agg


class FediLoRAServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FediLoRAServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self._has_lora = any(
            is_lora_a(name) or is_lora_b(name)
            for name, _ in self.task.model.named_parameters()
        )

    def execute(self):
        sampled_clients = self.message_pool.get("sampled_clients", [])
        if not sampled_clients:
            return

        num_tot_samples = sum(self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in sampled_clients)
        weights = torch.tensor(
            [self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples for client_id in sampled_clients],
            device=self.device,
            dtype=torch.float,
        )

        client_params = []
        client_ranks = []
        for client_id in sampled_clients:
            payload = self.message_pool[f"client_{client_id}"]
            param_dict = {name: param.data for name, param in payload["weight"]}
            client_params.append(param_dict)
            client_ranks.append(payload.get("lora_rank", None))

        scope = get_param(self.args, "fedilora_param_scope")
        if not self._has_lora:
            scope = "all"

        with torch.no_grad():
            for name, global_param in self.task.model.named_parameters():
                local_list = [params.get(name, None) for params in client_params]
                if any(p is None for p in local_list):
                    continue

                if is_lora_a(name):
                    agg = _aggregate_lora_param(local_list, weights, client_ranks, True, self.device)
                    if agg is not None:
                        global_param.data.copy_(agg)
                    continue
                if is_lora_b(name):
                    agg = _aggregate_lora_param(local_list, weights, client_ranks, False, self.device)
                    if agg is not None:
                        global_param.data.copy_(agg)
                    continue

                if scope == "lora":
                    continue

                for it, local_param in enumerate(local_list):
                    if it == 0:
                        global_param.data.copy_(weights[it] * local_param)
                    else:
                        global_param.data.add_(weights[it] * local_param)

    def send_message(self):
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }
