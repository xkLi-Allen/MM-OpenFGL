import copy
import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F

from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.model.vq import VectorQuantize
from mm_openfgl.flcore.gqt.gqt_config import config as gqt_config
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients


class GQTTrainer(FGLTrainer):
    """
    GQT trainer with pretrain and finetune phases.

    Pretrain:
    - Mask node features and reconstruct them from quantized embeddings.
    - Optimize the base encoder together with a vector-quantized tokenizer.

    Finetune:
    - Run standard downstream training on each client with pretrained weights.
    """

    def __init__(self, args):
        if not hasattr(args, "model") or "graph_transformer" not in args.model:
            args.model = ["graph_transformer"]
        if not hasattr(args, "gt_heads"):
            args.gt_heads = gqt_config.get("gt_heads", 4)
        super().__init__(args)

        self.gqt_cfg = gqt_config
        self.feature_dim = self.server.task.num_feats

        self.vq = VectorQuantize(
            args,
            codebook_size=self.gqt_cfg["codebook_size"],
            decay=self.gqt_cfg["vq_decay"],
            use_cosine_sim=self.gqt_cfg["use_cosine_sim"],
            kmeans_init=self.gqt_cfg["kmeans_init"],
            commitment_weight=self.gqt_cfg["commitment_weight"],
        ).to(self.device)

        self.recon_head = nn.Linear(args.hid_dim, self.feature_dim).to(self.device)

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")

        if os.path.exists(os.path.join(self.model_path, "gqt.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

        self.postprocess()

    def _load_pretrained_model(self, path):
        checkpoint = torch.load(os.path.join(path, "gqt.pth"), map_location="cpu")
        self.server.task.model.load_state_dict(checkpoint)

        tokenizer_path = os.path.join(path, "gqt_tokenizer.pth")
        if os.path.exists(tokenizer_path):
            tok_state = torch.load(tokenizer_path, map_location="cpu")
            self.vq.load_state_dict(tok_state["vq"])
            self.recon_head.load_state_dict(tok_state["recon_head"])

    def train(self):
        super().train()

    def pretrain(self):
        best_metric = float("inf")

        num_rounds = self.gqt_cfg["pretrain_rounds"]
        if num_rounds is None:
            num_rounds = self.args.num_rounds

        num_epochs = self.gqt_cfg["pretrain_epochs"]
        if num_epochs is None:
            num_epochs = getattr(self.args, "num_pretrain_epochs", self.args.num_epochs)

        for round_id in range(num_rounds):
            sampled_clients = sorted(
                random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac))
            )
            print(f"round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients

            self.server.send_message()

            for client_id in sampled_clients:
                self._sync_client_weights(client_id)

                local_vq = copy.deepcopy(self.vq).to(self.device)
                local_recon = copy.deepcopy(self.recon_head).to(self.device)

                optimizer = self.clients[client_id].task.default_optim([
                    {
                        "params": self.clients[client_id].task.model.parameters(),
                        "lr": self.args.lr,
                        "weight_decay": self.args.weight_decay,
                    },
                    {
                        "params": local_vq.parameters(),
                        "lr": self.gqt_cfg["tokenizer_lr"],
                        "weight_decay": self.gqt_cfg["tokenizer_weight_decay"],
                    },
                    {
                        "params": local_recon.parameters(),
                        "lr": self.gqt_cfg["tokenizer_lr"],
                        "weight_decay": self.gqt_cfg["tokenizer_weight_decay"],
                    },
                ])

                for _ in range(num_epochs):
                    self.train_epoch(client_id, self.clients[client_id].task.model, local_vq, local_recon, optimizer)

                self.clients[client_id].send_message()
                self.message_pool[f"client_{client_id}"]["gqt_vq_state"] = local_vq.state_dict()
                self.message_pool[f"client_{client_id}"]["gqt_recon_state"] = local_recon.state_dict()

            self.server.execute()
            self._aggregate_tokenizer(sampled_clients)

            metric = self.evaluate_pretrain()
            if metric < best_metric:
                best_metric = metric
                torch.save(self.server.task.model.state_dict(), os.path.join(self.model_path, "gqt.pth"))
                torch.save(
                    {
                        "vq": self.vq.state_dict(),
                        "recon_head": self.recon_head.state_dict(),
                    },
                    os.path.join(self.model_path, "gqt_tokenizer.pth"),
                )

    def train_epoch(self, client_id, model, vq, recon_head, optimizer):
        model.train()
        vq.train()
        recon_head.train()

        data_pack = self._get_gqt_data(self.clients[client_id].task)
        data = copy.deepcopy(data_pack["data"])
        train_mask = data_pack["train_mask"].to(data.x.device)

        data = self._to_device(data)

        orig_x = data.x.clone()
        masked_x, mask = self._mask_features(data.x, train_mask, self.gqt_cfg["mask_rate"])
        if mask.sum().item() == 0:
            return

        data.x = masked_x

        logits, embeddings, _, _ = model(data)
        quantized, _, vq_loss, _ = vq(embeddings)

        recon = recon_head(quantized[mask])
        target = orig_x[mask]

        recon_loss = F.mse_loss(recon, target)
        sem_loss = 1 - F.cosine_similarity(quantized[mask], embeddings[mask], dim=-1).mean()

        loss = self.gqt_cfg["recon_weight"] * recon_loss + vq_loss + self.gqt_cfg["sem_weight"] * sem_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    def evaluate_pretrain(self):
        total_samples = 0
        total_loss = 0.0

        self.server.task.model.eval()
        self.vq.eval()
        self.recon_head.eval()

        for client_id in range(self.args.num_clients):
            task = self.clients[client_id].task
            data_pack = self._get_gqt_data(task)
            data = self._to_device(data_pack["data"])
            mask = data_pack.get("val_mask", data_pack["train_mask"]).to(data.x.device)

            with torch.no_grad():
                logits, embeddings, _, _ = self.server.task.model(data)
                quantized, _, vq_loss, _ = self.vq(embeddings)
                recon = self.recon_head(quantized[mask])
                target = self._to_device(task.processed_data["data"]).x[mask]
                recon_loss = F.mse_loss(recon, target)
                sem_loss = 1 - F.cosine_similarity(quantized[mask], embeddings[mask], dim=-1).mean()
                loss = self.gqt_cfg["recon_weight"] * recon_loss + vq_loss + self.gqt_cfg["sem_weight"] * sem_loss

            total_loss += loss.item() * task.num_samples
            total_samples += task.num_samples

        avg_loss = total_loss / max(total_samples, 1)
        print(f"Pretrain Evaluation - Loss: {avg_loss:.4f}")
        return avg_loss

    def postprocess(self):
        mix = self.gqt_cfg["feature_mix"]
        if mix <= 0:
            return

        self.server.task.model.eval()
        self.vq.eval()
        self.recon_head.eval()

        for client_id in range(self.args.num_clients):
            task = self.clients[client_id].task
            self._apply_tokenized_features(task, mix)

    def _apply_tokenized_features(self, task, mix):
        data_pack = self._get_gqt_data(task)
        data = self._to_device(data_pack["data"])

        with torch.no_grad():
            logits, embeddings, _, _ = self.server.task.model(data)
            quantized, _, _, _ = self.vq(embeddings)
            recon = self.recon_head(quantized)

            data.x = (1.0 - mix) * data.x + mix * recon

        if hasattr(task, "processed_data") and task.processed_data is not None:
            task.processed_data["data"].x = data.x
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict):
            if "data" in task.splitted_data:
                task.splitted_data["data"].x = data.x
            if "forward_data" in task.splitted_data:
                task.splitted_data["forward_data"].x = data.x

    def _get_gqt_data(self, task):
        if hasattr(task, "processed_data") and task.processed_data is not None:
            return task.processed_data
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict) and "forward_data" in task.splitted_data:
            data = task.splitted_data["forward_data"]
            if hasattr(task, "train_mask") and task.train_mask is not None:
                train_mask = task.train_mask
            else:
                train_mask = torch.ones(data.num_nodes, dtype=torch.bool, device=data.x.device)
            val_mask = getattr(task, "val_mask", None)
            if val_mask is None:
                val_mask = train_mask
            return {"data": data, "train_mask": train_mask, "val_mask": val_mask}
        raise AttributeError("Task has neither processed_data nor forward_data for GQT pretrain.")

    def _mask_features(self, features, train_mask, mask_rate):
        train_indices = torch.where(train_mask)[0]
        num_train_nodes = len(train_indices)
        num_masked = int(num_train_nodes * mask_rate)

        if num_masked == 0:
            mask = torch.zeros(features.size(0), dtype=torch.bool, device=features.device)
            return features, mask

        shuffled_train_indices = train_indices[torch.randperm(num_train_nodes)]
        masked_train_indices = shuffled_train_indices[:num_masked]

        mask = torch.zeros(features.size(0), dtype=torch.bool, device=features.device)
        mask[masked_train_indices] = True

        masked_features = features.clone()
        masked_features[masked_train_indices] = 0

        return masked_features, mask

    def _sync_client_weights(self, client_id):
        with torch.no_grad():
            server_msg = self.message_pool.get("server", {})
            weights = server_msg.get("weight", [])
            for ((_, local_param), (_, global_param)) in zip(
                self.clients[client_id].task.model.named_parameters(), weights
            ):
                local_param.data.copy_(global_param)

    def _to_device(self, data):
        if hasattr(data, "to"):
            return data.to(self.device)
        return data

    def _aggregate_tokenizer(self, sampled_clients):
        vq_states = [self.message_pool[f"client_{cid}"]["gqt_vq_state"] for cid in sampled_clients]
        recon_states = [self.message_pool[f"client_{cid}"]["gqt_recon_state"] for cid in sampled_clients]

        self.vq.load_state_dict(self._average_state_dict(vq_states, self.vq.state_dict()))
        self.recon_head.load_state_dict(self._average_state_dict(recon_states, self.recon_head.state_dict()))

    def _average_state_dict(self, states, ref_state):
        if not states:
            return ref_state

        avg_state = {}
        for key in ref_state.keys():
            stacked = torch.stack([state[key].float() for state in states], dim=0)
            avg_tensor = stacked.mean(dim=0)
            avg_state[key] = avg_tensor.to(ref_state[key].dtype)
        return avg_state
