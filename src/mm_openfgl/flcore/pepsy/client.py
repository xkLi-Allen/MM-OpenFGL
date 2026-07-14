import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.pepsy.pepsy_model import Model


class PepsyClient(BaseClient):
    """
    PepsyClient implements the client-side logic for the PEPsy (Personalization via
    Prompt Synthesis) algorithm. Wraps the base model with a PEPsy Model wrapper
    and performs standard FedAvg training with named parameter synchronization.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(PepsyClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        # self.task.load_custom_model(Model(self.task.model))

    def initialize(self,global_model):

        self.task.load_custom_model(Model(copy.deepcopy(global_model)))

        enc = self.task.model.multi_encoder
        n_local = self.task.num_samples
        if hasattr(enc, 'id_embedding') and isinstance(enc.id_embedding, nn.Parameter):
            dim = enc.id_embedding.shape[1]
            enc.id_embedding = nn.Parameter(
                nn.init.xavier_normal_(torch.empty(n_local, dim, device=self.device))
            )
        if hasattr(enc, 'result_embed') and isinstance(enc.result_embed, nn.Parameter):
            dim = enc.result_embed.shape[1]
            enc.result_embed = nn.Parameter(
                nn.init.xavier_normal_(torch.empty(n_local, dim, device=self.device))
            )
    _SKIP_PARAMS = ("id_embedding", "result_embed")

    def _is_shareable(self, name):
        return not any(skip in name for skip in self._SKIP_PARAMS)

    def execute(self):
        """
        Executes the local training process. This method first synchronizes the local model
        with the global model parameters received from the server, and then trains the model
        on the client's local data.
        """
        with torch.no_grad():
            local_iter = ((n, p) for n, p in self.task.model.named_parameters() if self._is_shareable(n))
            for ((_, local_param), (_, global_param)) in zip(local_iter, self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)
        self.task.train()


    def send_message(self):
        """
        Sends a message to the server containing the model parameters after training
        and the number of samples in the client's dataset.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": [(n, p) for n, p in self.task.model.named_parameters() if self._is_shareable(n)]
            }

