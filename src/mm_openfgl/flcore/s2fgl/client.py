
import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedspa.acm import ACM
from mm_openfgl.utils.metrics import compute_supervised_metrics
from mm_openfgl.flcore.s2fgl.util import get_unnormalized_low_freq_matrix,normalize_tensor,select_important_nodes_lis_K,federated_knowledge_distillation_loss,calculate_fgma_loss


class S2fglClient(BaseClient):
    """
    S2fglClient implements the client-side logic for the S2FGL (Spectral Structural
    Federated Graph Learning) algorithm. Uses an ACM model with frequency decomposition,
    NLIR (Node-Level Information Redistribution) via federated knowledge distillation,
    and FGMA (Feature-Graph Mutual Alignment) loss on important nodes. Exchanges
    per-class prototypes with the server.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(S2fglClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.local_prototype = {}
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
        self.important_nodes_k = select_important_nodes_lis_K(self.task.data,self.task.train_mask, self.device)

    def custom_forward(self, data):
        return self.task.model.forward(data,self.task.train_mask, self.adj_low_unnormalized, self.adj_low,
                                                            self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)


    def execute(self):
        if self._g2text_mode:
            with torch.no_grad():
                for (_, p_local), p_global in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                    if p_local.shape == p_global.shape:
                        p_local.data.copy_(p_global)
            self.task.train()
            return
        with torch.no_grad():
            for ((name,local_param), global_param) in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)
        self.task.train()
        self.update_local_prototype()

    def update_local_prototype(self):
        """
        Updates the local prototypes for each class after local training. The prototypes are calculated 
        as the mean of the embeddings of the samples belonging to each class.
        """
        if self._g2text_mode:
            return
        with torch.no_grad():
            embedding = self.task.evaluate(mute=True)["embedding"]
            for class_i in range(self.task.num_global_classes):
                selected_idx = self.task.train_mask.to(self.device) & (self.task.data.y.to(self.device) == class_i)
                if selected_idx.sum() == 0:
                    self.local_prototype[class_i] = torch.zeros(self.args.hid_dim).to(self.device)
                else:
                    input = embedding[selected_idx]
                    self.local_prototype[class_i] = torch.mean(input, dim=0)

    def train(self,splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data

        self.task.model.eval()
        with torch.no_grad():
            logits, embedding_g, v_rep_g, t_rep_g = self.task.model.forward(splitted_data["data"],splitted_data["train_mask"], self.adj_low_unnormalized, self.adj_low,
                                                            self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)
        
        
        self.task.model.train()
        if self.args.task == "modal_retrieval" and hasattr(self.task, "retrieval_model"):
            self.task.retrieval_model.train()
        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            if self.args.task == "modal_retrieval" and hasattr(self.task, "optim_retrieval"):
                self.task.optim_retrieval.zero_grad()
            logits, embedding, v_rep, t_rep = self.task.model.forward(splitted_data["data"],splitted_data["train_mask"], self.adj_low_unnormalized, self.adj_low,
                                                            self.adj_high, self.fr_high_g_list, self.fr_low_g_list, self.mlp_list)
            if self.args.task == "modal_match":
                loss, _, _ = self.task.loss_fn(v_rep, t_rep, splitted_data["train_mask"])
            elif self.args.task == "modal_retrieval":
                proj_t, proj_v = self.task.retrieval_model(v_rep, t_rep)
                loss = self.task.info_nce_loss(proj_v, proj_t, splitted_data["train_mask"])
            else:
                loss = self.task.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
            
            sub_features = embedding[self.important_nodes_k]
            sub_g = embedding_g[self.important_nodes_k]
            if self.message_pool["round"] == 0:
                global_prototype = {class_i: torch.zeros_like(embedding[0]).to(self.device) for class_i in range(self.task.num_global_classes)}
            else:
                global_prototype = self.message_pool["server"]["global_prototype"]
            NLIR_loss = federated_knowledge_distillation_loss(embedding, embedding_g, global_prototype,
                                                                temperature=1, lamb=100)

            FGMA_loss = calculate_fgma_loss(sub_features, sub_g, 10)

            loss += 0.05 * NLIR_loss
            loss += FGMA_loss
            loss.backward()
            self.task.optim.step()
            if self.args.task == "modal_retrieval" and hasattr(self.task, "optim_retrieval"):
                self.task.optim_retrieval.step()


    def evaluate(self,splitted_data=None,mute=False):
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
            
        prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
        if not mute:
            print(prefix+info)
        return eval_output

    def send_message(self):
        if self._g2text_mode and not self.local_prototype:
            for c in range(self.task.num_global_classes):
                self.local_prototype[c] = torch.zeros(self.args.hid_dim, device=self.device)
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters()),
                "local_prototype": self.local_prototype,
            }

    
