import os
import math
import torch
import random
from mm_openfgl.trainers.trainer import FGLTrainer

class GraphClipTrainer(FGLTrainer):
    def __init__(self, args):
        super().__init__(args)
        self.cls_weight = 1.0
        
        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")
        self._init_logit_scale()
        if os.path.exists(os.path.join(self.model_path, "graphclip.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(os.path.join(self.model_path, "graphclip.pth"))
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()
        
    
    def train(self):
        # Local fine-tuning on each client with the pretrained weights; no aggregation.
        sampled_clients = list(range(self.args.num_clients))
        self.message_pool["round"] = 0
        self.message_pool["sampled_clients"] = sampled_clients

        # broadcast pretrained server weights to all clients
        self.server.send_message()

        for client_id in sampled_clients:
            if self.args.task == "g2text":
                self.clients[client_id].task.loader = self.client_loaders[client_id]
            # sync weights then fine-tune locally
            with torch.no_grad():
                server_msg = self.message_pool.get("server", {})
                weights = server_msg.get("weight", [])
                for ((_, local_param), (_, global_param)) in zip(self.clients[client_id].task.model.named_parameters(), weights):
                    local_param.data.copy_(global_param)

            # local fine-tuning (reuse node_cls trainer loop if available)
            if hasattr(self.clients[client_id].task, "train"):
                self.clients[client_id].task.train()

        self.evaluate()
        print("-"*50)

    
    
    def train_epoch(self, model, optimizer, data):
        model.train()
        optimizer.zero_grad()
        
        logits, embeddings, vision_embeddings, text_embeddings = model(data["data"])
        loss = self.loss_fn(embeddings, vision_embeddings, text_embeddings, data["train_mask"], logits=logits, labels=data["data"].y, logit_scale=getattr(model, "logit_scale", None))
        loss.backward()
        optimizer.step()
        # print(loss.item())
        return model


    def pretrain(self):
        self.ce_loss = torch.nn.CrossEntropyLoss()
        best_metric = 0
        # print(self.clients[0].task.processed_data["data"])
        for round_id in range(self.args.num_pretrain_epochs):
            sampled_clients = sorted(random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac)))
            print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients
            self.server.send_message()
            for client_id in sampled_clients:
                with torch.no_grad():
                    for ((name,local_param), (_,global_param)) in zip(self.clients[client_id].task.model.named_parameters(), self.message_pool["server"]["weight"]):
                        local_param.data.copy_(global_param)
                optimizer = self.clients[client_id].task.default_optim(self.clients[client_id].task.model.parameters(),lr=1e-3, weight_decay=5e-4)
                for epoch in range(self.args.num_epochs):
                    self.train_epoch(self.clients[client_id].task.model, optimizer, self.clients[client_id].task.processed_data)
                    # self.clients[client_id].task.model = model
                
                self.clients[client_id].send_message()
            self.server.execute()

            metric = self.evaluate_pretrain()
            
            if metric > best_metric:
                best_metric = metric
                torch.save(self.server.task.model.state_dict(), os.path.join(self.model_path,"graphclip.pth"))


    def _load_pretrained_model(self, path):
        if os.path.isdir(path):
            return
        print(path)
        checkpoint = torch.load(path, map_location='cpu')
        self.server.task.model.load_state_dict(checkpoint)


    def loss_fn(self, embeddings, vision_embedding, text_embedding, mask, logits=None, labels=None, logit_scale=None):
        mask = mask.bool()
        embeddings = embeddings[mask]
        vision_feature = vision_embedding[mask]
        text_feature = text_embedding[mask]

        embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)
        vision_feature = vision_feature / (vision_feature.norm(dim=1, keepdim=True) + 1e-8)
        text_feature = text_feature / (text_feature.norm(dim=1, keepdim=True) + 1e-8)

        if logit_scale is None:
            scale = 1.0
        else:
            scale = logit_scale.exp().clamp(max=100)

        logits_v = scale * torch.matmul(embeddings, vision_feature.t())
        logits_t = scale * torch.matmul(embeddings, text_feature.t())
        labels_ce = torch.arange(logits_v.size(0)).long().to(self.device)
        contrastive_loss = (self.ce_loss(logits_v, labels_ce) + self.ce_loss(logits_t, labels_ce)) / 2

        cls_loss = 0
        if logits is not None and labels is not None:
            cls_loss = self.ce_loss(logits[mask], labels[mask])

        return contrastive_loss + self.cls_weight * cls_loss
    
    def evaluate_pretrain(self):
        total_samples = 0
        results = []
        for client_id in range(self.args.num_clients):
            if self.args.evaluation_mode == "local_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_clip(self.clients[client_id].task.model, self.clients[client_id].task.processed_data)
            elif self.args.evaluation_mode == "global_model_on_local_data":
                num_samples = self.clients[client_id].task.num_samples
                result = self.evaluate_clip(self.server.task.model, self.clients[client_id].task.processed_data)
            elif self.args.evaluation_mode == "local_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_clip(self.clients[client_id].task.model, self.server.task.processed_data)
            elif self.args.evaluation_mode == "global_model_on_global_data":
                num_samples = self.server.task.num_samples
                result = self.evaluate_clip(self.server.task.model, self.server.task.processed_data)
            total_samples += num_samples
            results.append(result)
        weighted_result = sum([results[i] * (self.clients[i].task.num_samples / total_samples) for i in range(self.args.num_clients)])
        print(f"Pretrain Evaluation - Accuracy: {weighted_result:.4f}")
        return weighted_result
        
    def evaluate_clip(self, model, data):
        model.eval()
        with torch.no_grad():
            logits, embeddings, vision_embeddings, text_embeddings = model(data["data"])
            embedding = embeddings[data["val_mask"]]
            vision_feature = vision_embeddings[data["val_mask"]]
            text_feature = text_embeddings[data["val_mask"]]

            embedding = embedding / (embedding.norm(dim=1, keepdim=True) + 1e-8)
            vision_feature = vision_feature / (vision_feature.norm(dim=1, keepdim=True) + 1e-8)
            text_feature = text_feature / (text_feature.norm(dim=1, keepdim=True) + 1e-8)

            scale = getattr(model, "logit_scale", torch.tensor(0.0, device=self.device, dtype=embedding.dtype)).exp().clamp(max=100)
            logits_v = scale * torch.matmul(embedding, vision_feature.t())
            logits_t = scale * torch.matmul(embedding, text_feature.t())
            labels = torch.arange(logits_v.size(0)).long().to(self.device)

            acc_v = (logits_v.argmax(dim=1) == labels).float().mean().item()
            acc_t = (logits_t.argmax(dim=1) == labels).float().mean().item()
            return (acc_v + acc_t)/2

    def _init_logit_scale(self):
        def attach(model):
            if not hasattr(model, "logit_scale"):
                model.logit_scale = torch.nn.Parameter(torch.ones([]) * math.log(1/0.07))
        attach(self.server.task.model)
        for c in self.clients:
            attach(c.task.model)
    
