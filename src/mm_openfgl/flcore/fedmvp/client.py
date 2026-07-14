

import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.utils.basic_utils import get_sub_module
import copy


class FedMvpClient(BaseClient):
    """
    FedMvpClient implements the client-side logic for the FedMVP (Federated Missing
    Visual/Text Preprocessing) algorithm. Uses pretrained cross-modal decoders from
    the server to reconstruct missing modalities (visual or text) by concatenating
    decoded features, then performs standard FedAvg training.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedMvpClient, self).__init__(args, client_id, data, data_dir, message_pool, device)

    def initialize(self, global_model,v2t_decoder, t2v_decoder):
        self.v2t_decoder = v2t_decoder
        self.t2v_decoder = t2v_decoder

        for name,param in global_model.named_parameters():
            try:
                sub_module_b, attr_name = get_sub_module(self.task.model, name)
            except AttributeError:
                continue
            new_param = copy.deepcopy(param)
            setattr(sub_module_b, attr_name, new_param)

        self.task.load_custom_model(self.task.model)
        self.v2t_decoder.eval()
        self.t2v_decoder.eval()
        with torch.torch.no_grad():
            if self.task.data.v_dim == 0:
                modal_fix = self.t2v_decoder(self.task.processed_data["data"].x)
                self.task.processed_data["data"].x = torch.cat([modal_fix, self.task.processed_data["data"].x], dim=1)
                self.task.processed_data["data"].v_dim = modal_fix.shape[1]
                print("fix missing visual modality")
            elif self.task.data.t_dim == 0:
                modal_fix = self.v2t_decoder(self.task.processed_data["data"].x)
                self.task.processed_data["data"].x = torch.cat([self.task.processed_data["data"].x, modal_fix], dim=1)
                self.task.processed_data["data"].t_dim = modal_fix.shape[1]
                print("fix missing text modality")
            else:
                print("modal iid")

    def execute(self):

        with torch.no_grad():
            for ((name, local_param), (ng,global_param)) in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                
                local_param.data.copy_(global_param)

        self.task.train()

    def send_message(self):

        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters())
            }

    