import torch
import itertools
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.lg.lg_config import config
class LGServer(BaseServer):
    """
    LGServer implements the server-side logic for the LG-FedAvg (Local-Global FedAvg)
    algorithm. Aggregates all client parameters via FedAvg but only broadcasts the
    last ``num_layers_keep`` layers to clients, keeping earlier layers local.
    """
    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        """
        Initializes the LGServer.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global dataset accessible by the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between server and clients.
            device (torch.device): Device to run the computations on.
        """
        super(LGServer, self).__init__(args, global_data, data_dir, message_pool, device)
        all_keys = list(self.task.model.state_dict().keys())
        total_num_layers = len(all_keys)
        self.w_glob_keys = all_keys[total_num_layers - config["num_layers_keep"]:]
   
    def execute(self):
        """
        Aggregates all model parameters from clients via weighted averaging (FedAvg-style).
        """
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for (local_param, global_param) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        # print(it,global_param.data.shape, local_param.shape)
                        global_param.data += weight * local_param
        
    def send_message(self):
        """
        Broadcasts only the last ``num_layers_keep`` layers to clients.
        """
        self.message_pool["server"] = {
            "weight": list(self.task.model.parameters())[ -config["num_layers_keep"] :]
        }