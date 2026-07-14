import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedexp.fedexp_config import config


class FedExpClient(BaseClient):
    """
    Client for FedExP (extrapolated federated averaging).
    Reuses standard local training; only the server update changes.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        self.fedexp_config = config

    def execute(self):
        # Sync from server then perform local training
        with torch.no_grad():
            for (_, local_param), (_, global_param) in zip(
                self.task.model.named_parameters(), self.message_pool["server"]["weight"]
            ):
                local_param.data.copy_(global_param)
        self.task.train()

    def send_message(self):
        # Share trained weights and sample size with server
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
        }
