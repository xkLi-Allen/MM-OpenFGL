import os
import random
import torch
import copy
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.model.moe import MoE
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients

class DomainSpecificDecoder(nn.Module):
    """Decoder for specific graph domains"""
    
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


class SPDDecoder(nn.Module):
    """Shortest Path Distance decoder"""
    
    def __init__(self, input_dim: int):
        super().__init__()
        self.decoder = nn.Sequential(
            nn.Linear(input_dim * 2, input_dim),
            nn.LayerNorm(input_dim),
            nn.GELU(),
            nn.Linear(input_dim, 1)
        )
        
    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x_i, x_j], dim=-1)
        return self.decoder(x)

class UniGraph2Trainer(FGLTrainer):
    def __init__(self, args):
        super(UniGraph2Trainer, self).__init__(args)
        self.moe = MoE(self.server.task.num_feats, self.server.task.num_feats, num_experts=2,num_selected_experts=1).to(self.device)
        
        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")
        
        if os.path.exists(os.path.join(self.model_path, "unigraph2.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            emb_dim = args.hid_dim * getattr(args, 'num_layers', 2)
            self.decoder = DomainSpecificDecoder(input_dim=emb_dim, output_dim=self.server.task.num_feats).to(self.device)
            self.spd_decoder = SPDDecoder(emb_dim).to(self.device)
            self.mask_token = nn.Parameter(torch.randn(self.server.task.num_feats)).to(self.device)
            self.spd_matrixs = []
            for client_id in range(self.args.num_clients):
                self.spd_matrixs.append(self.compute_spd_matrix(client_id))
            print("-preprocess done-")
            self.pretrain()
        self.postprocess()

    def _load_pretrained_model(self, path):
        checkpoint = torch.load(os.path.join(path, "unigraph2.pth"), map_location='cpu')
        self.server.task.model.load_state_dict(checkpoint)

        checkpoint = torch.load(os.path.join(path, "unigraph2_moe.pth"), map_location='cpu')
        self.moe.load_state_dict(checkpoint)

    def train(self):
        super().train()

    def postprocess(self):
        alpha = 0.5
        self.moe.eval()
        with torch.no_grad():
            for client_id in range(self.args.num_clients):
                orig_x = self.clients[client_id].task.processed_data["data"].x
                aligned_x = self.moe(orig_x)
                self.clients[client_id].task.processed_data["data"].x = (1.0 - alpha) * orig_x + alpha * aligned_x


    def pretrain(self):

        best_metric = torch.inf
        num_pretrain_rounds = getattr(self.args, "num_pretrain_epochs", self.args.num_rounds)

        for round_id in range(num_pretrain_rounds):
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients
            self.server.send_message()
            for client_id in sampled_clients:
                with torch.no_grad():
                    for ((_,local_param), (_,global_param)) in zip(self.clients[client_id].task.model.named_parameters(), self.message_pool["server"]["weight"]):
                        local_param.data.copy_(global_param)
                    
                optimizer = self.clients[client_id].task.default_optim([
                    {'params': self.clients[client_id].task.model.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                    {'params': self.moe.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                    {'params': self.decoder.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                    {'params': self.spd_decoder.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}
                ])
                for epoch in range(self.args.num_epochs):
                    self.train_epoch(self.clients[client_id].task.model, client_id,optimizer)
                    # self.clients[client_id].task.model = model
                self.clients[client_id].send_message()
            self.server.execute()

            metric = self.evaluate_pretrain()
            print(metric,best_metric)
            if metric < best_metric:
                best_metric = metric
                torch.save(self.server.task.model.state_dict(), os.path.join(self.model_path, "unigraph2.pth"))
                torch.save(self.moe.state_dict(), os.path.join(self.model_path, "unigraph2_moe.pth"))


    
    def train_epoch(self,model, client_id , optimizer, gamma = 2.0):
        model.train()
        data = copy.deepcopy(self.clients[client_id].task.processed_data["data"])
        optimizer.zero_grad()
        masked_x, mask = self._mask_features(data.x, self.clients[client_id].task.processed_data["train_mask"])

        aligned_x = self.moe(masked_x)
        data.x = aligned_x

        output = model(data)
        logits, embeddings = output[0], output[1]


        reconstructed = self.decoder(embeddings[mask])
        original = self.clients[client_id].task.processed_data["data"].x[mask]
        similarity = F.cosine_similarity(reconstructed, original, dim=-1)
        reconstruction_loss = (1 - similarity).pow(gamma).mean()
        spd_loss = self._compute_spd_loss(embeddings, self.spd_matrixs[client_id])

        loss = reconstruction_loss + spd_loss

        loss.backward()
        optimizer.step()



    def compute_spd_matrix(self,client_id):
        """Compute shortest path distance matrix for a graph"""
        data = copy.deepcopy(self.clients[client_id].task.processed_data["data"])
        num_nodes = data.x.shape[0]
        spd_matrix = torch.full((num_nodes, num_nodes), float('inf'), device=self.device)
        
        # Convert graph to adjacency matrix (keep on same device to avoid dtype/device mismatch)
        adj_matrix = torch.zeros((num_nodes, num_nodes), device=self.device)
        src, dst = data.edge_index
        adj_matrix[src, dst] = 1
        adj_matrix[dst, src] = 1  # Undirected graph
        
        # Initialize SPD matrix with direct connections
        spd_matrix[adj_matrix == 1] = 1
        mask = torch.eye(num_nodes, dtype=torch.bool, device=spd_matrix.device)
        spd_matrix.masked_fill_(mask, 0)

        spd_matrix = spd_matrix.contiguous()
        # Floyd-Warshall algorithm
        for k in range(num_nodes):
            through_k = spd_matrix[:, k].view(-1, 1) + spd_matrix[k, :].view(1, -1)
            torch.minimum(spd_matrix, through_k, out=spd_matrix)

        # Replace unreachable pairs (inf) with a large finite value to avoid NaNs downstream
        finite_mask = torch.isfinite(spd_matrix)
        if finite_mask.any():
            max_dist = spd_matrix[finite_mask].max()
            spd_matrix[~finite_mask] = max_dist + 1
        else:
            spd_matrix[~finite_mask] = 0

        return spd_matrix
    
    def _compute_spd_loss(
        self,
        embeddings: torch.Tensor,
        spd_matrix: torch.Tensor,
        num_samples = 1000
    ) -> torch.Tensor:
        """Compute shortest path distance loss"""
        num_nodes = embeddings.size(0)
        # spd_pred = torch.zeros_like(spd_matrix)
        all_pairs = torch.combinations(torch.arange(num_nodes, device=self.device), r=2)

        # 随机选择正样本
        num_pos_samples = min(num_samples, len(all_pairs))
        pos_indices = torch.randperm(len(all_pairs))[:num_pos_samples]
        pos_pairs = all_pairs[pos_indices]
        
        # 获取正样本的真实SPD值
        pos_spd_true = spd_matrix[pos_pairs[:, 0], pos_pairs[:, 1]]
        
        # 2. 采样负样本（不存在的边或距离较远的边）
        num_neg_samples = int(num_pos_samples)
        
        # 方法1: 完全随机采样负样本
        neg_pairs = torch.randint(0, num_nodes, (num_neg_samples, 2), device=self.device)
        # 确保不是自环且不是重复的正样本
        neg_pairs = neg_pairs[neg_pairs[:, 0] != neg_pairs[:, 1]]

        neg_spd_true = spd_matrix[neg_pairs[:, 0], neg_pairs[:, 1]]
        
        pos_emb_i = embeddings[pos_pairs[:, 0]]
        pos_emb_j = embeddings[pos_pairs[:, 1]]
        pos_spd_pred = self.spd_decoder(pos_emb_i, pos_emb_j).squeeze(-1)
        
        neg_emb_i = embeddings[neg_pairs[:, 0]]
        neg_emb_j = embeddings[neg_pairs[:, 1]]
        neg_spd_pred = self.spd_decoder(neg_emb_i, neg_emb_j).squeeze(-1)
        
        pos_loss = F.mse_loss(pos_spd_pred, pos_spd_true)
        neg_loss = F.mse_loss(neg_spd_pred, neg_spd_true)
        
        # 组合正负样本损失
        total_loss = pos_loss +  neg_loss
        
        return total_loss
    
    def _mask_features(
        self,
        features: torch.Tensor,
        train_mask,
        mask_rate: float = 0.2
    ):
        """Randomly mask node features"""
        train_indices = torch.where(train_mask)[0]
        num_train_nodes = len(train_indices)
        num_masked = int(num_train_nodes * mask_rate)

        # Create mask
        shuffled_train_indices = train_indices[torch.randperm(num_train_nodes)]
        masked_train_indices = shuffled_train_indices[:num_masked]
        
        mask = torch.zeros(features.size(0), dtype=torch.bool, device=features.device)
        mask[masked_train_indices] = True

        # Apply mask
        masked_features = features.clone()
        masked_features[masked_train_indices] = self.mask_token
        
        return masked_features, mask
    
    def evaluate_pretrain(self):
        total_samples = 0
        results = []
        for client_id in range(self.args.num_clients):
            if self.args.evaluation_mode == "local_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_unigraph2(client_id)
            elif self.args.evaluation_mode == "global_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_unigraph2(client_id)
            elif self.args.evaluation_mode == "local_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_unigraph2(client_id)
            elif self.args.evaluation_mode == "global_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_unigraph2(client_id)
            total_samples += num_samples
            results.append(result)
        weighted_result = sum([results[i] * (self.clients[i].task.num_samples / total_samples) for i in range(self.args.num_clients)])
        print(f"Pretrain Evaluation Loss: {weighted_result:.4f}")
        return weighted_result
    
    def evaluate_unigraph2(self,client_id):
        self.clients[client_id].task.model.eval()
        with torch.no_grad():
            data = copy.deepcopy(self.clients[client_id].task.processed_data["data"])
            masked_x, mask = self._mask_features(data.x, self.clients[client_id].task.processed_data["train_mask"])

            aligned_x = self.moe(masked_x)
            data.x = aligned_x

            output = self.clients[client_id].task.model(data)
            logits, embeddings = output[0], output[1]


            reconstructed = self.decoder(embeddings[mask])
            original = self.clients[client_id].task.processed_data["data"].x[mask]
            similarity = F.cosine_similarity(reconstructed, original, dim=-1)
            reconstruction_loss = (1 - similarity).pow(2.0).mean()
            spd_loss = self._compute_spd_loss(embeddings, self.spd_matrixs[client_id])

            loss = reconstruction_loss + spd_loss
        return loss




