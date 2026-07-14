
import torch
import numpy as np
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedlap.fedlap_config import config
from mm_openfgl.flcore.fedlap.fedlap_model import FedLap_Model

class FedLapServer(BaseServer):
    """
    FedLapServer implements the server-side logic for the FedLap (Federated Laplacian)
    algorithm. Handles cross-client edge effects in the distributed Arnoldi iteration
    for global Laplacian eigenvector computation. Builds a routing table for cross-client
    edges, computes global degrees, and performs FedAvg weighted aggregation.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):

        super(FedLapServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.q_global = torch.randn(self.task.num_samples)
        self.r = config["r"]
        self.H = torch.zeros(self.r+1, self.r)
        self.global_degrees = []
        self.task.load_custom_model(FedLap_Model(base_model=self.task.model,
                                                 num_eigenvectors=config["r"]))
    def initialize(self):
        num_nodes = self.task.num_samples
        node_to_client = torch.full((num_nodes,), -1, dtype=torch.long,device=self.device)
        self.routing_table = {}
        for client_id in self.message_pool["sampled_clients"]:
            global_map = self.message_pool[f"client_{client_id}"]["global_map"]
            for local_node_idx, global_node_idx in enumerate(global_map):
                node_to_client[global_node_idx] = client_id
                self.routing_table[global_node_idx] = (client_id, local_node_idx)
        global_degrees = torch.zeros(num_nodes,device=self.device)
        src = self.task.data.edge_index[0]
        dst = self.task.data.edge_index[1]
        global_degrees.scatter_add_(0, src, torch.ones_like(src, dtype=torch.float,device=src.device))

        for client_id in self.message_pool["sampled_clients"]:

            global_node_indices = list(self.message_pool[f"client_{client_id}"]["global_map"].values())
            self.global_degrees.append(global_degrees[global_node_indices])

        client_src = node_to_client[src]
        client_dst = node_to_client[dst]

        mask = (client_src != -1) & (client_dst != -1) & (client_src != client_dst)
        cross_src = src[mask]
        cross_dst = dst[mask]
        self.cross_edges = torch.stack([cross_src, cross_dst], dim=1)
        

    def arnoldi(self,qs_collected, cross_effects):
        for (gid_src, gid_dst) in self.cross_edges:
            if gid_src not in self.routing_table or gid_dst not in self.routing_table:
                continue
                
            src_c_idx, src_l_idx = self.routing_table[gid_src]
            dst_c_idx, dst_l_idx = self.routing_table[gid_dst]
            
            val = qs_collected[src_c_idx][src_l_idx]
            cross_effects[dst_c_idx][dst_l_idx] += val
        
        return cross_effects
    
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
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }
        
    



