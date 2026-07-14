import torch
from mm_openfgl.flcore.base import BaseClient


class GFSEClient(BaseClient):
    """GFSE client: sync global weights, local train, send updates."""

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device)

    def execute(self):
        with torch.no_grad():
            for ((_, local_param), (_, global_param)) in zip(
                self.task.model.named_parameters(),
                self.message_pool["server"]["weight"],
            ):
                local_param.data.copy_(global_param)

        self.task.train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
        }
