


from math import e
import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedlap.fedlap_config import config
from mm_openfgl.flcore.fedlap.fedlap_model import FedLap_Model

class FedLapClient(BaseClient):
    """
    FedLapClient implements the client-side logic for the FedLap (Federated Laplacian)
    algorithm. Computes local parts of the Laplacian-vector product using distributed
    Arnoldi iteration. Structural embeddings (Laplacian eigenvectors) are added to node
    features. The model wraps a base model with a learnable spectral weight matrix W.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedLapClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.task.load_custom_model(FedLap_Model(base_model=self.task.model,
                                                 num_eigenvectors=config["r"]))

        self.task._forward = self.custom_forward
        self.V_k = []

        self.message_pool[f"client_{client_id}"] = {
            "global_map": self.task.data.global_map
        }
    
    def custom_forward(self, data):
        base = self.task.model.base_model
        _, representation, v_rep, t_rep = base(data)

        struct_emb = torch.matmul(self.eigenvalues, self.task.model.W)
        struct_emb = self.task.model.norm(struct_emb)
        embedding = representation + struct_emb

        logits = base.classifier(embedding)
        return logits, embedding, v_rep, t_rep


    def initialize(self,global_degrees):
        q_piece = torch.randn(self.task.data.num_nodes)
        self.V_k.append(q_piece)
        self.global_degrees = global_degrees

    
    def arnoldi(self):
        q_collected = self.arnoldi_compute_local_part(self.V_k[-1])
        cross_effect = torch.zeros(self.task.data.num_nodes)
        return q_collected, cross_effect

    def arnoldi_compute_local_part(self, q_vector):
        """计算 L*q 的本地部分: D*q - A_local*q"""
        v = q_vector.to(self.device)
        d_q = self.global_degrees * v
        
        # A_local * q (使用 PyG utils)
        from torch_geometric.utils import to_dense_adj
        if self.task.data.edge_index.shape[1] > 0:
            adj_dense = to_dense_adj(self.task.data.edge_index, max_num_nodes=self.task.data.num_nodes)[0]

            a_q_local = torch.matmul(adj_dense, v)
        else:
            a_q_local = torch.zeros_like(v)
            
        self.partial_Lq = d_q - a_q_local
        return v.detach().cpu() # 返回 q 用于加密聚合
    
    def arnoldi_apply_cross_part(self, cross_effect_vector):
        """合成最终结果: local - cross"""
        return self.partial_Lq.cpu() - cross_effect_vector.cpu()
    
    def set_spectral_data(self, U, L):
        self.local_eigenvectors = U
        self.eigenvalues = L
        self.eigenvalues = self.eigenvalues.to(self.device)

    def execute(self):
        with torch.no_grad():
            for ((_,local_param), (name,global_param)) in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):

                local_param.data.copy_(global_param)

        self.task.train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.named_parameters())
            }
        

    
