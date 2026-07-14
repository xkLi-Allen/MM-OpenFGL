import torch
from typing import Optional
from mm_openfgl.flcore.base import BaseClient


class FedSSPClient(BaseClient):
    """
    A lightweight FedSSP client adapted to the MM_OpenFGL training loop.

    We follow the framework contract:
    - Pull global weights from ``message_pool['server']['weight']`` before local training.
    - Train locally using ``task.train`` while injecting a consensus regularizer on the
      batch-level embedding mean.
    - Push local weights and the tracked embedding mean back to the server via ``message_pool``.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        self.current_mean: Optional[torch.Tensor] = None
        self.tau = getattr(args, "tau_weight", 1.0)
        self._original_loss_fn = getattr(self.task, 'loss_fn', None)

    def _get_custom_loss_fn(self):
        """Build a loss fn that wraps the task's original loss_fn with a consensus penalty."""
        original = self._original_loss_fn

        def custom_loss_fn(*args, **kwargs):
            result = original(*args, **kwargs)
            base_loss = result[0] if isinstance(result, tuple) else result

            emb = args[0] if args else None
            if emb is not None and hasattr(emb, 'dim') and emb.dim() >= 2:
                self.current_mean = emb.mean(dim=0)

            consensus = None
            if "server" in self.message_pool:
                consensus = self.message_pool["server"].get("consensus", None)
            if consensus is None or self.current_mean is None:
                return result

            consensus = consensus.to(self.current_mean.device)
            penalty = 0.5 * self.tau * torch.mean((self.current_mean - consensus) ** 2)

            if isinstance(result, tuple):
                return (base_loss + penalty,) + result[1:]
            return base_loss + penalty

        return custom_loss_fn

    def execute(self):
        # sync weights from server
        if "server" in self.message_pool and "weight" in self.message_pool["server"]:
            with torch.no_grad():
                for (_, local_param), (_, global_param) in zip(
                    self.task.model.named_parameters(), self.message_pool["server"]["weight"]
                ):
                    local_param.data.copy_(global_param)

        # plug in consensus-aware loss and train locally
        self.task.loss_fn = self._get_custom_loss_fn()
        self.task.train()

    def send_message(self):
        # provide weights, sample count, and the latest embedding mean (if computed)
        payload = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
        }
        if self.current_mean is not None:
            payload["consensus"] = self.current_mean.detach().clone()
        self.message_pool[f"client_{self.client_id}"] = payload
