import torch
import numpy as np

from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedkd.fedkd_config import config
class FedKDServer(BaseServer):
    """
    FedKDServer implements the server-side logic for the Federated Knowledge Distillation (FedKD)
    algorithm. The server reconstructs student model updates from SVD-compressed representations
    received from clients, averages the reconstructed updates across clients, and re-compresses
    the aggregated update using SVD for communication-efficient broadcasting.

    Attributes:
        aggregated_para (dict): Aggregated and SVD-compressed parameter updates.
    """
    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        """
        Initializes the FedKDServer.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global dataset accessible by the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between server and clients.
            device (torch.device): Device to run the computations on.
        """
        super(FedKDServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.aggregated_para = None
   
    def execute(self):
        """
        Reconstructs student updates from SVD-compressed form, averages them across clients,
        and re-compresses the aggregated update using SVD with an energy threshold that
        increases linearly over communication rounds.
        """
        with torch.no_grad():
            energy=config["tmin"]+((1+self.message_pool["round"])/self.args.num_rounds)*(config["tmax"]-config["tmin"])
            self.aggregated_para = {name:[] for name in self.message_pool[f"client_0"]["compressed_update"]}
            for name in self.message_pool[f"client_0"]["compressed_update"]:
                for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                    compressed_update = self.message_pool[f"client_{client_id}"]["compressed_update"]
                    if len(compressed_update[name])==3:
                        # print(compressed_update[name][0].shape,compressed_update[name][1].shape,compressed_update[name][2].shape)
                        self.aggregated_para[name].append(compressed_update[name][0]*compressed_update[name][1]@compressed_update[name][2])
                    else:
                        self.aggregated_para[name].append(compressed_update[name])
                        # print(self.aggregated_para[name])
                # print(len(self.aggregated_para[name]))
                self.aggregated_para[name]=np.mean(self.aggregated_para[name],axis=0)
            for name in self.aggregated_para:
                if len(self.aggregated_para[name].shape)>1 and 'embeddings' not in name:
                    u, sigma, v = np.linalg.svd(self.aggregated_para[name], full_matrices=False)
                    if np.sum(np.square(sigma))==0:
                        continue
                    else:
                        threshold=0
                        for singular_value_num in range(len(sigma)):
                            if np.sum(np.square(sigma[:singular_value_num]))>=energy*np.sum(np.square(sigma)):
                                threshold=singular_value_num
                                break
                        u=u[:,:threshold]
                        sigma=sigma[:threshold]
                        v=v[:threshold,:]
                        self.aggregated_para[name]=[u,sigma,v]
            
        
    def send_message(self):
        """
        Sends the SVD-compressed aggregated parameter update to all clients.
        """
        self.message_pool["server"] = {
            "aggregated_para": self.aggregated_para
        }