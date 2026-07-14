import torch
import itertools
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.lg.lg_config import config

class LGClient(BaseClient):
    """
    LGClient implements the client-side logic for the LG-FedAvg (Local-Global FedAvg)
    algorithm. Only the last ``num_layers_keep`` layers of the model are shared globally;
    earlier layers remain local. The client syncs only global keys from the server,
    trains the full model locally, and sends all parameters back.
    """
    
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the LGClient.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(LGClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        all_keys = list(self.task.model.state_dict().keys())
        total_num_layers = len(all_keys)
        self.w_glob_keys = all_keys[total_num_layers - config["num_layers_keep"]:]
        
        print(self.w_glob_keys)
    def execute(self):
        """
        Syncs only the last ``num_layers_keep`` layers from the server's global model,
        then trains the full model locally.
        """

        with torch.no_grad():
            for i, key in enumerate(self.w_glob_keys):

                self.task.model.state_dict()[key].data.copy_(self.message_pool["server"]["weight"][i].data)

        self.task.train()

    def send_message(self):
        """
        Sends all model parameters and sample count to the server.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters())
            }
        
        
        