import copy
import torch
import torch.nn as nn
from torch.optim import Adam
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.pepsy.pepsy_model import Model


class PepsyServer(BaseServer):
    """
    PepsyServer implements the server-side logic for the PEPsy (Personalization via
    Prompt Synthesis) algorithm. Wraps the server model with a PEPsy Model wrapper
    and performs standard FedAvg aggregation on named parameters.
    """
    _SKIP_PARAMS = ("id_embedding", "result_embed")

    def __init__(self, args,global_data, data_dir, message_pool, device):
        super(PepsyServer, self).__init__(args,global_data, data_dir, message_pool, device)

    def _is_shareable(self, name):
        return not any(skip in name for skip in self._SKIP_PARAMS)

    def initialize(self):
        self.task.load_custom_model(Model(copy.deepcopy(self.task.model)))

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                server_params = ((n, p) for n, p in self.task.model.named_parameters() if self._is_shareable(n))
                for ((_,local_param), (_,global_param)) in zip(self.message_pool[f"client_{client_id}"]["weight"], server_params):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def send_message(self):
        """
        Sends a message to the clients containing the updated global model parameters after 
        aggregation.
        """
        self.message_pool["server"] = {
            "weight": [(n, p) for n, p in self.task.model.named_parameters() if self._is_shareable(n)]
        }

    def save_global_model(self, save_path):
        """
        Save the global model to the specified path.

        Args:
            save_path (str): Path to save the global model.
        """
        torch.save(self.task.model.state_dict(), save_path)
        print(f"Global model saved to {save_path}")
