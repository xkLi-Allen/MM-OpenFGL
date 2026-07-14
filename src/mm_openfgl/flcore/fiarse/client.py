from __future__ import annotations
from email.policy import strict
from turtle import st
from typing import Dict, List
import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fiarse.model import wrap_model_with_fiarse
from mm_openfgl.utils.basic_utils import get_sub_module
import copy

class FIARSEClient(BaseClient):
    """Client implementation for FIARSE within mm_openfgl."""

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        self.task.model = wrap_model_with_fiarse(self.task.model).to(device)
        self.cached_state: Dict[str, torch.Tensor] | None = None
        self.current_mask: Dict[str, torch.Tensor] | None = None
        self.profile: Dict[str, object] | None = None

    def execute(self):
        server_payload = self.message_pool.get("server", {})
        client_payload = server_payload.get("client_payload", {}).get(self.client_id)

        if client_payload is None:
            # Fallback to global state if personalized payload is not supplied
            global_state = server_payload.get("global_state")
            if global_state is None:
                raise RuntimeError("FIARSEClient: missing global model state from server message.")
            client_payload = {
                "state_dict": global_state,
                "mask": {},
                "profile": {
                    "available_modalities": self._infer_modalities(),
                    "compute_level": 1.0,
                },
            }

        mask = client_payload.get("mask", {})
        profile = client_payload.get("profile", {
            "available_modalities": self._infer_modalities(),
            "compute_level": 1.0,
        })

        self.profile = profile
        
        # Load the personalised state from server payload when available; fall back to global_state
        state_dict = client_payload.get("state_dict", {})
        model_state = self.task.model.state_dict()

        # Apply parameters that both exist and share compatible shapes; skip the rest to tolerate heterogeneity
        for name, tensor in state_dict.items():
            if name not in model_state:
                continue
            target_tensor = model_state[name]
            if target_tensor.shape != tensor.shape:
                continue
            model_state[name] = tensor.to(self.device)

        # Also include any remaining compatible params from global_state (already on server side model) for missing keys
        for name, param in self.message_pool["server"].get("global_state", []):
            if name not in model_state:
                continue
            if model_state[name].shape != param.shape:
                continue
            model_state[name] = param.detach().to(self.device)

        self.task.model.load_state_dict(model_state, strict=False)

        self.task.model.generate_mask(profile, mask_override={k: v.to(self.device) for k, v in mask.items()})

        # Reset optimiser with the masked parameters
        optim_class = self.task.default_optim
        self.task.optim = optim_class(self.task.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)

        # Clone to decouple from in-place training updates
        self.cached_state = {k: v.detach().clone() for k, v in self.task.model.named_parameters()}

        # Track optimizer steps for downstream normalization
        self._local_update_steps = 0
        optim_step = self.task.optim.step

        def _counting_step(*args, **kwargs):
            result = optim_step(*args, **kwargs)
            self._local_update_steps += 1
            return result

        self.task.optim.step = _counting_step
        try:
            self.task.train()
        finally:
            self.task.optim.step = optim_step

    def send_message(self):
        if self.cached_state is None:
            raise RuntimeError("FIARSEClient: local model state cache not created before send_message.")

        updated_state = {k: v.detach().clone() for k, v in self.task.model.named_parameters()}

        gradient = {}
        for name, cached_tensor in self.cached_state.items():
            gradient[name] = cached_tensor - updated_state[name]

        self.current_mask = self.task.model.current_mask

        train_metrics = self.task.evaluate(self.task.processed_data)
        loss_train = float(train_metrics.get("loss_train", 0.0))

        local_lr = float(self.task.optim.param_groups[0]["lr"]) if self.task.optim.param_groups else float(self.args.lr)
        local_steps = int(getattr(self, "_local_update_steps", getattr(self.args, "num_epochs", 1)))

        message = {
            "num_samples": self.task.num_samples,
            "gradient": gradient,
            "mask": {k: v.detach().clone().cpu() for k, v in (self.current_mask or {}).items()},
            "loss": loss_train,
            "profile": {
                "available_modalities": self._infer_modalities(),
                "compute_level": float(self.profile.get("compute_level", 1.0)) if self.profile else 1.0,
            },
            "updated_state": updated_state,
            "local_lr": local_lr,
            "local_steps": local_steps,
        }

        self.message_pool[f"client_{self.client_id}"] = message

    def _infer_modalities(self) -> List[str]:
        modalities: List[str] = []
        if getattr(self.task.data, "v_dim", 0) > 0:
            modalities.append("image")
        if getattr(self.task.data, "t_dim", 0) > 0:
            modalities.append("text")
        tab_dim = self.task.data.x.size(1) - getattr(self.task.data, "v_dim", 0) - getattr(self.task.data, "t_dim", 0)
        if tab_dim > 0:
            modalities.append("tabular")
        if not modalities:
            modalities = ["image"]
        return modalities
