
import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseServer

class ReeflServer(BaseServer):
    """
    ReeflServer implements the server-side logic for the REEFL (Resource-Efficient
    Early-Exit FL) algorithm. Aggregates both the main model and early exit layer
    parameters separately via FedAvg weighted averaging.
    """
    def __init__(self, args,global_data, data_dir, message_pool, device):
        super(ReeflServer, self).__init__(args,global_data, data_dir, message_pool, device)
        self.early_exit = nn.Linear(self.args.hid_dim, self.task.num_global_classes).to(self.device)

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for (local_param, global_param) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for (local_param, global_param) in zip(self.message_pool[f"client_{client_id}"]["early_exit"], self.early_exit.parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param


    def send_message(self):
        self.message_pool["server"] = {
            "weight": list(self.task.model.parameters())
        }
