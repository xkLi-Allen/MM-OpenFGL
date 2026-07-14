import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedilora.fedilora_config import get_param
from mm_openfgl.flcore.fedilora._utils import (
    is_lora_a,
    is_lora_b,
    infer_global_rank,
    get_client_rank,
    build_rank_mask,
    apply_rank_mask,
    cosine_similarity,
)


class FediLoRAClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FediLoRAClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self._grad_hook_handles = []
        self._server_lora_snapshot = {}
        self._global_rank = infer_global_rank(self.task.model.named_parameters())
        self._rank = get_client_rank(args, client_id, self._global_rank)

    def _register_rank_grad_mask(self):
        if self._rank is None:
            return
        for name, param in self.task.model.named_parameters():
            if not param.requires_grad:
                continue
            if is_lora_a(name):
                mask = build_rank_mask(param, self._rank, True)
            elif is_lora_b(name):
                mask = build_rank_mask(param, self._rank, False)
            else:
                continue
            if mask is None:
                continue
            self._grad_hook_handles.append(param.register_hook(lambda grad, m=mask: grad * m))

    def _clear_grad_hooks(self):
        for h in self._grad_hook_handles:
            h.remove()
        self._grad_hook_handles = []

    def _sync_from_server(self):
        server_msg = self.message_pool.get("server", {})
        params = server_msg.get("weight", None)
        if params is None:
            return
        with torch.no_grad():
            for ((_, local_param), (_, global_param)) in zip(self.task.model.named_parameters(), params):
                local_param.data.copy_(global_param)
        self._snapshot_global_lora()
        self._apply_rank_mask()

    def _snapshot_global_lora(self):
        self._server_lora_snapshot = {}
        for name, param in self.task.model.named_parameters():
            if is_lora_a(name):
                self._server_lora_snapshot[name] = param.data.detach().clone()

    def _apply_rank_mask(self):
        if self._rank is None:
            return
        with torch.no_grad():
            for name, param in self.task.model.named_parameters():
                if is_lora_a(name):
                    apply_rank_mask(param, self._rank, True)
                elif is_lora_b(name):
                    apply_rank_mask(param, self._rank, False)

    def _apply_lora_editing(self):
        if not get_param(self.args, "fedilora_edit_enabled"):
            return
        round_id = int(self.message_pool.get("round", 0))
        if round_id <= 0:
            return
        if not self._server_lora_snapshot:
            return

        similarities = []
        for name, param in self.task.model.named_parameters():
            if not is_lora_a(name):
                continue
            global_param = self._server_lora_snapshot.get(name, None)
            if global_param is None:
                continue
            local_view = param[: self._rank] if self._rank is not None else param
            global_view = global_param[: self._rank] if self._rank is not None else global_param
            sim = cosine_similarity(local_view, global_view, eps=float(get_param(self.args, "fedilora_similarity_eps")))
            similarities.append((sim.item(), name, param, global_param))

        if not similarities:
            return

        similarities.sort(key=lambda x: x[0])
        topk = int(get_param(self.args, "fedilora_edit_topk"))
        topk = max(topk, 1)
        selected = similarities[:topk]

        for sim_value, name, param, global_param in selected:
            gamma = sim_value
            if get_param(self.args, "fedilora_similarity_clamp"):
                gamma = max(0.0, min(1.0, gamma))
            local_view = param[: self._rank] if self._rank is not None else param
            global_view = global_param[: self._rank] if self._rank is not None else global_param
            updated = gamma * local_view + (1.0 - gamma) * global_view
            with torch.no_grad():
                if self._rank is not None:
                    param[: self._rank].copy_(updated)
                else:
                    param.copy_(updated)

    def execute(self):
        self._sync_from_server()
        self._register_rank_grad_mask()
        self.task.train()
        self._clear_grad_hooks()
        self._apply_rank_mask()
        self._apply_lora_editing()

    def send_message(self):
        payload = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
        }
        if self._rank is not None:
            payload["lora_rank"] = int(self._rank)
        self.message_pool[f"client_{self.client_id}"] = payload
