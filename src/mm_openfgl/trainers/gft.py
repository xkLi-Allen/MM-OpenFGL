import os
import torch
import random
from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.model.vq import VectorQuantize
from mm_openfgl.model.gft import Pretrain_Model
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients
from torch_geometric.utils import mask_feature, dropout_edge

class GFTTrainer(FGLTrainer):
    def __init__(self, args):
        self._pretrain_args = args

        super(GFTTrainer, self).__init__(args)

        num_feats = self.server.task.num_feats
        args.num_feats = num_feats

        emb_dim = self._detect_emb_dim()

        self.emb_proj = torch.nn.Linear(emb_dim, args.hid_dim).to(self.device)

        self.vq = VectorQuantize(args).to(self.device)
        self.feat_recon = torch.nn.Linear(args.hid_dim, num_feats).to(self.device)
        self.topo_recon = torch.nn.Linear(args.hid_dim, args.hid_dim).to(self.device)
        self.topo_sem_recon = torch.nn.Linear(args.hid_dim * 2, num_feats * 2).to(self.device)
        self.pretrain_model = Pretrain_Model(args, self.vq, self.feat_recon, self.topo_recon, self.topo_sem_recon).to(self.device)

        self.preprocess()

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")
        if os.path.exists(os.path.join(self.model_path,"gft.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(os.path.join(self.model_path))
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()
        
        # After pretraining, update clients and server with pretrain_model
        self._inject_pretrain_model()


    def _detect_emb_dim(self):
        """Detect the actual embedding dimension from the backbone model."""
        model = self.server.task.model
        if hasattr(model, 'classifier') and hasattr(model.classifier, 'in_features'):
            return model.classifier.in_features
        return self.args.hid_dim

    def preprocess(self):
        super().preprocess()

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
                    for (local_param, (_, global_param)) in zip(self.clients[client_id].task.model.parameters(), self.message_pool["server"]["weight"]):
                        local_param.data.copy_(global_param)
                optimizer = self.clients[client_id].task.default_optim([
                    {'params': self.clients[client_id].task.model.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                    {'params': self.pretrain_model.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                    {'params': self.emb_proj.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
                ])
                for epoch in range(self.args.num_epochs):
                    model = self.train_epoch(client_id, self.clients[client_id].task.model, optimizer)
                    self.clients[client_id].task.model = model
                
                self.clients[client_id].send_message()
            self.server.execute()
            
            # Evaluate and save the best model
            metric = self.evaluate_pretrain()
            print(metric, best_metric)
            if metric < best_metric:
                best_metric = metric
                torch.save(self.server.task.model.state_dict(), os.path.join(self.model_path,"gft.pth"))
                torch.save(self.pretrain_model.state_dict(), os.path.join(self.model_path,"gft_pretrain.pth"))
    
    def train_epoch(self, client_id, model, optimizer):
        model.train()
        self.pretrain_model.train()
        data = self.clients[client_id].task.processed_data["data"]

        aug_graph = data.clone()
        aug_graph.x, _ = mask_feature(data.x)
        aug_graph.edge_index, _ = dropout_edge(data.edge_index, p=0.2)

        logits, embeddings, vision_embeddings, text_embeddings = model(aug_graph)
        embeddings = self.emb_proj(embeddings)

        quantize, indices, feat_recon_loss, topo_recon_loss, topo_sem_recon_loss, sem_recon_loss, commit_loss = self.pretrain_model(embeddings, data, aug_graph)

        optimizer.zero_grad()
        loss = self.loss_fn(feat_recon_loss, topo_recon_loss, topo_sem_recon_loss, sem_recon_loss, commit_loss)
        loss.backward()
        optimizer.step()

        return model
    
    def loss_fn(self, feat_recon_loss, topo_recon_loss, topo_sem_recon_loss, sem_recon_loss, commit_loss):
        return feat_recon_loss + topo_recon_loss + topo_sem_recon_loss + sem_recon_loss + commit_loss

    def _load_pretrained_model(self, path):
        checkpoint = torch.load(os.path.join(path,"gft.pth"), map_location='cpu')
        self.server.task.model.load_state_dict(checkpoint)

        checkpoint = torch.load(os.path.join(path,"gft_pretrain.pth"), map_location='cpu')
        self.pretrain_model.load_state_dict(checkpoint)

    def evaluate_pretrain(self):
        total_samples = 0
        results = []
        for client_id in range(self.args.num_clients):
            if self.args.evaluation_mode == "local_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_gft(client_id)
            elif self.args.evaluation_mode == "global_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_gft(client_id)
            elif self.args.evaluation_mode == "local_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_gft(client_id)
            elif self.args.evaluation_mode == "global_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_gft(client_id)
            total_samples += num_samples
            results.append(result)
        weighted_result = sum([results[i] * (self.clients[i].task.num_samples / total_samples) for i in range(self.args.num_clients)])
        print(f"Pretrain Evaluation Loss: {weighted_result:.4f}")
        return weighted_result
    
    def evaluate_gft(self, client_id):
        self.clients[client_id].task.model.eval()
        self.pretrain_model.eval()
        with torch.no_grad():
            data = self.clients[client_id].task.processed_data["data"]

            aug_graph = data.clone()
            aug_graph.x, _ = mask_feature(data.x)
            aug_graph.edge_index, _ = dropout_edge(data.edge_index, p=0.2)

            logits, embeddings, _, _ = self.clients[client_id].task.model(aug_graph)
            embeddings = self.emb_proj(embeddings)

            quantize, indices, feat_recon_loss, topo_recon_loss, topo_sem_recon_loss, sem_recon_loss, commit_loss = self.pretrain_model(embeddings, data, aug_graph)

            loss = feat_recon_loss + topo_recon_loss + topo_sem_recon_loss + sem_recon_loss + commit_loss
        return loss.item()
    
    def _inject_pretrain_model(self):
        """Inject pretrain_model and emb_proj into clients and server for downstream task usage."""
        for client in self.clients:
            client.pretrain_model = self.pretrain_model
            client.pretrain_model.eval()
            client.emb_proj = self.emb_proj
            
            num_classes = getattr(client.task, 'num_global_classes', getattr(client.task, 'num_classes', 0))
            if getattr(client, 'use_lin_clf', False) and num_classes > 0:
                num_heads = getattr(self.pretrain_model.vq, 'heads', 1)
                code_dim = self.pretrain_model.vq.dim
                client.num_heads = num_heads
                client.code_dim = code_dim

                client.linear_decoder = torch.nn.Linear(
                    code_dim * num_heads,
                    num_classes * num_heads
                ).to(self.device)

                client.decoder_optim = client.task.default_optim(client.linear_decoder.parameters())
        
        # Inject to server
        self.server.pretrain_model = self.pretrain_model
        self.server.pretrain_model.eval()
        
        # Initialize server's linear decoder
        server_nc = getattr(self.server.task, 'num_global_classes', getattr(self.server.task, 'num_classes', 0))
        if getattr(self.server, 'use_lin_clf', False) and server_nc > 0:
            num_heads = getattr(self.pretrain_model.vq, 'heads', 1)
            code_dim = self.pretrain_model.vq.dim

            self.server.linear_decoder = torch.nn.Linear(
                code_dim * num_heads,
                server_nc * num_heads
            ).to(self.device)







    