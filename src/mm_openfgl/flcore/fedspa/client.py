import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient
from torch_geometric.utils import to_scipy_sparse_matrix
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from mm_openfgl.utils.metrics import compute_supervised_metrics
from mm_openfgl.flcore.fedspa.acm import ACM
import numpy as np
def get_unnormalized_low_freq_matrix(edge_index,num_nodes):

    values = torch.ones(edge_index.shape[1], dtype=torch.float).to(edge_index.device)
    adj_low_unnormalized = torch.sparse_coo_tensor(edge_index,values,size=(num_nodes, num_nodes))
    
    return adj_low_unnormalized

def normalize_tensor(mx, eqvar=None):
    """
    Row-normalize sparse matrix
    """
    rowsum = torch.sum(mx, 1)
    if eqvar:
        r_inv = torch.pow(rowsum, -1 / eqvar).flatten()
        r_inv[torch.isinf(r_inv)] = 0.0
        r_mat_inv = torch.diag(r_inv)
        mx = torch.mm(r_mat_inv, mx)
        return mx

    else:
        r_inv = torch.pow(rowsum, -1).flatten()
        r_inv[torch.isinf(r_inv)] = 0.0
        r_mat_inv = torch.diag(r_inv)
        mx = torch.mm(r_mat_inv, mx)
        return mx


class FedSPAClient(BaseClient):
    """
    FedSPAClient implements the client-side logic for the FedSPA (Federated Spectral and
    Performance-Aware) algorithm. Uses an ACM (Adaptive Channel Mixing) GNN model with
    low/high frequency decomposition. Computes Fisher information and spectral high-frequency
    ratio for frequency-aware aggregation on the server.
    """
    
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the FedSPAClient with an ACM model.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(FedSPAClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self._g2text_mode = args.task in ("g2text", "g2image")
        if self._g2text_mode:
            return
        self.task.load_custom_model(ACM(nfeat=self.task.num_feats, 
                                        nhid=args.hid_dim, 
                                        nclass=self.task.num_global_classes, 
                                        nlayers=args.num_layers, 
                                        dropout=args.dropout, 
                                        device=device))
        
        
        self.adj_low_unnormalized = get_unnormalized_low_freq_matrix(self.task.data.edge_index,self.task.data.x.shape[0]).to(device)
        eye_matrix = torch.eye(self.task.data.x.shape[0]).to(device)
        self.adj_low = (normalize_tensor(eye_matrix + self.adj_low_unnormalized.to_dense())).to(device)
        self.adj_high = (torch.eye(self.task.data.x.shape[0]).to(device) - self.adj_low).to(device).to_sparse()
        self.fr_low_g_list = []
        self.fr_high_g_list = []
        self.mlp_list = []
        for gcn_layer in self.task.model.gcns:
            fr_low_g = gcn_layer.att_vec_low_unk
            self.fr_low_g_list.append(fr_low_g)

            fr_high_g = gcn_layer.att_vec_high_unk
            self.fr_high_g_list.append(fr_high_g)

            mlp_g = gcn_layer.att_vec_mlp
            self.mlp_list.append(mlp_g)
        self.task._forward = self.custom_forward
        
    def custom_forward(self, data):
        return self.task.model.forward(data,self.task.train_mask, self.adj_low_unnormalized, self.adj_low,
                                                            self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)

    def execute(self):
        if self._g2text_mode:
            with torch.no_grad():
                server_msg = self.message_pool.get("server", {})
                server_named = server_msg.get("named_weight")
                if server_named is not None:
                    server_map = dict(server_named)
                    for name, p_local in self.task.model.named_parameters():
                        p_global = server_map.get(name)
                        if p_global is not None and p_local.shape == p_global.shape:
                            p_local.data.copy_(p_global.to(p_local.device))
                else:
                    for p_local, p_global in zip(self.task.model.parameters(), server_msg.get("weight", [])):
                        if p_local.shape == p_global.shape:
                            p_local.data.copy_(p_global.to(p_local.device))
            self.task.train()
            return
        with torch.no_grad():
            for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)
        self.task.train()

    def train(self,splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.processed_data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data
        
        self.task.model.train()
        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            logits, embedding,_,_ = self.task.model.forward(splitted_data["data"],splitted_data["train_mask"], self.adj_low_unnormalized, self.adj_low,
                                                            self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)
            loss = self.task.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
            loss.backward()
            self.task.optim.step()

    def fish_cal(self):
        data = self.task.data
        logits, embedding,_,_ = self.task.model.forward(data,self.task.train_mask, self.adj_low_unnormalized, self.adj_low,
                                                                self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)
        pre = F.log_softmax(logits, dim=1)
        log_likelihoods = pre.gather(1, data.y.view(-1, 1)).squeeze()
        self.task.model.zero_grad()
        log_likelihoods.mean().backward()
        average_grads = {name: param.grad.clone() for name, param in self.task.model.named_parameters() if param.grad is not None}
        fish_dict = {name: grad ** 2 for name, grad in average_grads.items()}
        return fish_dict

    def calculate_shigh(self, sampling_rate=0.2):
        data = self.task.data

        features = data.x
        num_nodes, num_features = features.shape
        features = features.cpu().numpy()
        edge_index = data.edge_index.cpu().numpy()
        adj_matrix = np.zeros((num_nodes, num_nodes))
        for i, j in zip(edge_index[0], edge_index[1]):
            adj_matrix[i, j] = 1
        degree_matrix = np.diag(np.sum(adj_matrix, axis=1))
        laplacian_matrix = degree_matrix - adj_matrix
        sampled_indices = np.random.choice(num_features, size=int(sampling_rate * num_features), replace=False)
        S_high_values = []
        for idx in sampled_indices:
            x_k = features[:, idx]
            numerator = x_k.T @ laplacian_matrix @ x_k
            denominator = x_k.T @ x_k
            if denominator != 0:
                S_high = numerator / denominator
                if not np.isnan(S_high):
                    S_high_values.append(S_high)

        if S_high_values:
            mean_shigh = np.mean(S_high_values)
        else:
            mean_shigh = np.nan

        return mean_shigh

    def evaluate(self,splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.splitted_data  # use splitted_data to evaluate model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data
        eval_output = {}
        self.task.model.eval()
        with torch.no_grad():
            logits_train, embedding_train,_,_  = self.task.model(splitted_data["data"], self.task.processed_data["train_mask"],self.adj_low_unnormalized, self.adj_low, self.adj_high, self.fr_low_g_list, self.fr_high_g_list, self.mlp_list)
            logits_val, embedding_val,_,_  = self.task.model(splitted_data["data"], self.task.processed_data["val_mask"],self.adj_low_unnormalized, self.adj_low, self.adj_high, self.fr_low_g_list, self.fr_high_g_list, self.mlp_list)
            logits_test, embedding_test,_,_  = self.task.model(splitted_data["data"], self.task.processed_data["test_mask"],self.adj_low_unnormalized, self.adj_low, self.adj_high, self.fr_low_g_list, self.fr_high_g_list, self.mlp_list)
            loss_train = self.task.loss_fn(embedding_train, logits_train, splitted_data["data"].y, splitted_data["train_mask"])
            loss_val = self.task.loss_fn(embedding_val, logits_val, splitted_data["data"].y, splitted_data["val_mask"])
            loss_test = self.task.loss_fn(embedding_test, logits_test, splitted_data["data"].y, splitted_data["test_mask"])
        
        eval_output["embedding"] = embedding_test
        eval_output["logits"] = logits_test
        eval_output["loss_train"] = loss_train
        eval_output["loss_val"] = loss_val
        eval_output["loss_test"] = loss_test

        metric_train = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_train[splitted_data["train_mask"]], labels=splitted_data["data"].y[splitted_data["train_mask"]], suffix="train")
        metric_val = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_val[splitted_data["val_mask"]], labels=splitted_data["data"].y[splitted_data["val_mask"]], suffix="val")
        metric_test = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_test[splitted_data["test_mask"]], labels=splitted_data["data"].y[splitted_data["test_mask"]], suffix="test")
        eval_output = {**eval_output, **metric_train, **metric_val, **metric_test}

        info = ""
        for key, val in eval_output.items():
            try:
                info += f"\t{key}: {val:.4f}"
            except:
                continue

        return eval_output



    def send_message(self):
        msg = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.parameters()),
        }
        if self._g2text_mode:
            msg["named_weight"] = [(name, param) for name, param in self.task.model.named_parameters()]
            msg["fish"] = {n: torch.zeros_like(p) for n, p in self.task.model.named_parameters()}
            msg["radio_diff"] = 0.5
        else:
            msg["fish"] = self.fish_cal()
            msg["radio_diff"] = self.calculate_shigh()
        self.message_pool[f"client_{self.client_id}"] = msg
        
        
        