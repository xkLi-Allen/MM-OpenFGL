import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedmac.fedmac_model import Model
class FedMacClient(BaseClient):
    """
    FedMacClient implements the client-side logic for the FedMAC (Federated Multi-modal
    Aggregated Classification) algorithm. Wraps the base model with a multi-modal Model
    wrapper supporting 2 modalities, syncs global weights, and trains locally.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedMacClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.task.load_custom_model(Model(self.task.model, num_modal=2, hidden_dim=self.task.num_feats//2))

    # def initialize(self, global_model):
        

    def execute(self):
        with torch.no_grad():
            for ((name,local_param), (_,global_param)) in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)

        self.task.train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.named_parameters())
            }