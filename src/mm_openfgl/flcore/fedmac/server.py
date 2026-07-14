


import torch
from mm_openfgl.flcore.base import BaseServer

class FedMacServer(BaseServer):
    """
    FedMacServer implements the server-side logic for the FedMAC (Federated Multi-modal
    Aggregated Classification) algorithm. Aggregates model updates from clients using
    weighted averaging based on sample counts, then broadcasts the updated global model.
    """
    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedMacServer, self).__init__(args, global_data, data_dir, message_pool, device)

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for ((_,local_param), (_,global_param)) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.named_parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        # print(it,global_param.data.shape, local_param.shape)
                        global_param.data += weight * local_param

    def send_message(self):
        """
        Sends a message to the clients containing the updated global model parameters after 
        aggregation.
        """
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }

    def save_global_model(self, save_path):
        """
        Save the global model to the specified path.

        Args:
            save_path (str): Path to save the global model.
        """
        torch.save(self.task.model.state_dict(), save_path)
        print(f"Global model saved to {save_path}")