import copy
import os
import random
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import dropout_edge, mask_feature, negative_sampling

from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.flcore.ragraph.ragraph_config import config as ragraph_config
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients
from mm_openfgl.model.ragraph import (
    RAGraphPromptEncoder,
    RAGraphProjector,
    RAGraphRetriever,
    RAGraphAdapter,
)


class RAGraphTrainer(FGLTrainer):
    def __init__(self, args):
        self._override_fl_algo = False
        if getattr(args, "fl_algorithm", None) == "ragraph":
            args.fl_algorithm = "fedavg"
            self._override_fl_algo = True
        super().__init__(args)
        if self._override_fl_algo:
            print("[RAGraph] fl_algorithm=ragraph is mapped to fedavg for the trainer pipeline.")

        self._apply_ragraph_config()

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")

        self.preprompt = RAGraphPromptEncoder(
            input_dim=self.server.task.num_feats,
            hid_dim=self.args.hid_dim,
            num_layers=self.args.num_layers,
            dropout=self.args.dropout,
        ).to(self.device)
        self.projector = RAGraphProjector(
            hid_dim=self.args.hid_dim,
            proj_dim=self.args.ragraph_proj_dim,
        ).to(self.device)

        if os.path.exists(os.path.join(self.model_path, "ragraph_preprompt.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

    def _apply_ragraph_config(self):
        for key, value in ragraph_config.items():
            arg_key = f"ragraph_{key}"
            if not hasattr(self.args, arg_key):
                setattr(self.args, arg_key, value)

    def _load_pretrained_model(self, path: str) -> None:
        preprompt_path = os.path.join(path, "ragraph_preprompt.pth")
        projector_path = os.path.join(path, "ragraph_projector.pth")
        if os.path.exists(preprompt_path):
            checkpoint = torch.load(preprompt_path, map_location="cpu")
            self.preprompt.load_state_dict(checkpoint)
        if os.path.exists(projector_path):
            checkpoint = torch.load(projector_path, map_location="cpu")
            self.projector.load_state_dict(checkpoint)

    def _save_pretrained_model(self, path: str) -> None:
        torch.save(self.preprompt.state_dict(), os.path.join(path, "ragraph_preprompt.pth"))
        torch.save(self.projector.state_dict(), os.path.join(path, "ragraph_projector.pth"))

    def _get_ragraph_data(self, task) -> dict:
        if hasattr(task, "processed_data") and task.processed_data is not None:
            return task.processed_data
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict):
            if "data" in task.splitted_data:
                return task.splitted_data
            if "forward_data" in task.splitted_data:
                return {"data": task.splitted_data["forward_data"]}
        raise AttributeError("Task has no processed_data or forward_data for RAGraph pretrain.")

    def _augment_data(self, data):
        if hasattr(data, "clone"):
            aug = data.clone()
        else:
            aug = copy.deepcopy(data)
        aug.x, _ = mask_feature(aug.x, p=self.args.ragraph_mask_rate)
        aug.edge_index, _ = dropout_edge(aug.edge_index, p=self.args.ragraph_edge_drop)
        return aug

    def _contrastive_loss(self, z1: torch.Tensor, z2: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is not None:
            mask = mask.bool()
            z1 = z1[mask]
            z2 = z2[mask]
        if z1.size(0) == 0:
            return torch.tensor(0.0, device=z1.device)

        z1 = F.normalize(z1, p=2, dim=-1)
        z2 = F.normalize(z2, p=2, dim=-1)
        logits = z1 @ z2.t() / max(self.args.ragraph_contrastive_temp, 1e-6)
        labels = torch.arange(z1.size(0), device=z1.device)
        ce = nn.CrossEntropyLoss()
        loss = 0.5 * (ce(logits, labels) + ce(logits.t(), labels))
        return loss

    def _dgi_loss(self, model: RAGraphPromptEncoder, data, embeddings: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is not None:
            mask = mask.bool()
        if mask is not None and mask.sum() == 0:
            return torch.tensor(0.0, device=embeddings.device)

        summary = embeddings[mask] if mask is not None else embeddings
        summary = summary.mean(dim=0)
        summary = torch.sigmoid(summary)

        if hasattr(data, "clone"):
            corrupt = data.clone()
        else:
            corrupt = copy.deepcopy(data)
        perm = torch.randperm(corrupt.x.size(0), device=corrupt.x.device)
        corrupt.x = corrupt.x[perm]
        neg_emb = model(corrupt)

        pos_score = (embeddings * summary).sum(dim=1)
        neg_score = (neg_emb * summary).sum(dim=1)
        if mask is not None:
            pos_score = pos_score[mask]
            neg_score = neg_score[mask]

        labels = torch.cat([torch.ones_like(pos_score), torch.zeros_like(neg_score)])
        logits = torch.cat([pos_score, neg_score])
        return F.binary_cross_entropy_with_logits(logits, labels)

    def _lp_loss(self, embeddings: torch.Tensor, edge_index: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        num_nodes = embeddings.size(0)
        edge_index = edge_index.long()
        if mask is not None:
            mask = mask.bool()
            edge_mask = mask[edge_index[0]] & mask[edge_index[1]]
            edge_index = edge_index[:, edge_mask]

        if edge_index.numel() == 0:
            return torch.tensor(0.0, device=embeddings.device)

        num_pos = edge_index.size(1)
        neg_edge = negative_sampling(
            edge_index=edge_index,
            num_nodes=num_nodes,
            num_neg_samples=num_pos,
        )
        pos_score = (embeddings[edge_index[0]] * embeddings[edge_index[1]]).sum(dim=1)
        neg_score = (embeddings[neg_edge[0]] * embeddings[neg_edge[1]]).sum(dim=1)

        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return pos_loss + neg_loss

    def _local_pretrain(
        self,
        model: RAGraphPromptEncoder,
        projector: RAGraphProjector,
        data,
        train_mask: Optional[torch.Tensor],
        optimizer: torch.optim.Optimizer,
    ) -> float:
        model.train()
        projector.train()
        total_loss = 0.0

        for _ in range(self._local_pretrain_epochs()):
            optimizer.zero_grad()
            view1 = self._augment_data(data)
            view2 = self._augment_data(data)

            h1 = model(view1)
            h2 = model(view2)
            z1 = projector(h1)
            z2 = projector(h2)

            loss_graphcl = self._contrastive_loss(z1, z2, train_mask)
            loss_dgi = self._dgi_loss(model, data, h1, train_mask)
            loss_lp = self._lp_loss(h1, data.edge_index, train_mask)

            loss = (
                self.args.ragraph_graphcl_weight * loss_graphcl
                + self.args.ragraph_dgi_weight * loss_dgi
                + self.args.ragraph_lp_weight * loss_lp
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        return total_loss / max(self._local_pretrain_epochs(), 1)

    def _local_pretrain_epochs(self) -> int:
        if self.args.ragraph_local_pretrain_epochs is not None:
            return int(self.args.ragraph_local_pretrain_epochs)
        return int(self.args.num_epochs)

    def _pretrain_rounds(self) -> int:
        if self.args.ragraph_pretrain_rounds is not None:
            return int(self.args.ragraph_pretrain_rounds)
        return int(self.args.num_pretrain_epochs)

    def pretrain(self):
        best_metric = float("inf")
        best_state = None
        best_proj = None

        for round_id in range(self._pretrain_rounds()):
            sampled_clients = sorted(
                random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac))
            )
            print(f"pretrain round # {round_id}\t\tsampled_clients: {sampled_clients}")

            local_states = []
            local_proj_states = []
            for client_id in sampled_clients:
                data_bundle = self._get_ragraph_data(self.clients[client_id].task)
                data = data_bundle["data"].to(self.device)
                train_mask = data_bundle.get("train_mask", None)
                if train_mask is not None:
                    train_mask = train_mask.to(self.device)

                local_model = copy.deepcopy(self.preprompt).to(self.device)
                local_proj = copy.deepcopy(self.projector).to(self.device)
                optimizer = torch.optim.Adam(
                    list(local_model.parameters()) + list(local_proj.parameters()),
                    lr=self.args.ragraph_pretrain_lr,
                    weight_decay=self.args.ragraph_pretrain_weight_decay,
                )

                loss = self._local_pretrain(local_model, local_proj, data, train_mask, optimizer)
                local_states.append((self.clients[client_id].task.num_samples, local_model.state_dict()))
                local_proj_states.append((self.clients[client_id].task.num_samples, local_proj.state_dict()))
                print(f"client {client_id} pretrain loss {loss:.4f}")

            self._aggregate_pretrain(local_states, local_proj_states)

            metric = self.evaluate_pretrain()
            if metric < best_metric:
                best_metric = metric
                best_state = copy.deepcopy(self.preprompt.state_dict())
                best_proj = copy.deepcopy(self.projector.state_dict())
                self._save_pretrained_model(self.model_path)

        if best_state is not None:
            self.preprompt.load_state_dict(best_state)
        if best_proj is not None:
            self.projector.load_state_dict(best_proj)

    def _aggregate_pretrain(self, local_states, local_proj_states):
        def _merge(states):
            total = sum([num for num, _ in states])
            merged = None
            for num_samples, state in states:
                weight = num_samples / max(total, 1)
                if merged is None:
                    merged = {k: v.clone().mul_(weight) for k, v in state.items()}
                else:
                    for k, v in state.items():
                        merged[k].add_(v * weight)
            return merged

        merged_state = _merge(local_states)
        merged_proj = _merge(local_proj_states)
        if merged_state is not None:
            self.preprompt.load_state_dict(merged_state)
        if merged_proj is not None:
            self.projector.load_state_dict(merged_proj)

    def evaluate_pretrain(self) -> float:
        total_loss = 0.0
        total_samples = 0
        self.preprompt.eval()
        self.projector.eval()

        for client_id in range(self.args.num_clients):
            data_bundle = self._get_ragraph_data(self.clients[client_id].task)
            data = data_bundle["data"].to(self.device)
            val_mask = data_bundle.get("val_mask", None)
            if val_mask is not None:
                val_mask = val_mask.to(self.device)

            with torch.no_grad():
                view1 = self._augment_data(data)
                view2 = self._augment_data(data)
                h1 = self.preprompt(view1)
                h2 = self.preprompt(view2)
                z1 = self.projector(h1)
                z2 = self.projector(h2)
                loss_graphcl = self._contrastive_loss(z1, z2, val_mask)
                loss_dgi = self._dgi_loss(self.preprompt, data, h1, val_mask)
                loss_lp = self._lp_loss(h1, data.edge_index, val_mask)
                loss = (
                    self.args.ragraph_graphcl_weight * loss_graphcl
                    + self.args.ragraph_dgi_weight * loss_dgi
                    + self.args.ragraph_lp_weight * loss_lp
                )

            num_samples = self.clients[client_id].task.num_samples
            total_loss += loss.item() * num_samples
            total_samples += num_samples

        avg_loss = total_loss / max(total_samples, 1)
        print(f"RAGraph Pretrain Loss: {avg_loss:.4f}")
        return avg_loss

    def _build_retriever(self, task) -> Tuple[RAGraphRetriever, bool]:
        data_bundle = self._get_ragraph_data(task)
        data = data_bundle["data"].to(self.device)
        train_mask = data_bundle.get("train_mask", None)
        if train_mask is not None:
            train_mask = train_mask.to(self.device)

        labels = self._extract_labels(data, train_mask)
        num_classes = labels.size(1) if labels is not None else 1

        retriever = RAGraphRetriever(
            preprompt=self.preprompt,
            num_class=num_classes,
            emb_size=self.args.hid_dim,
            query_graph_hop=self.args.ragraph_query_hop,
            retrieve_num=self.args.ragraph_retrieve_num,
            noise_retrieve_num=self.args.ragraph_noise_retrieve_num,
            noise_std=self.args.ragraph_noise_std,
            retrieve_weight=self.args.ragraph_retrieve_weight,
            max_resource_nodes=self.args.ragraph_max_resource_nodes,
            device=self.device,
        )
        retriever.build(data, train_mask, labels)
        use_label_rag = self.args.ragraph_use_label_rag and labels is not None
        return retriever, use_label_rag

    def _extract_labels(self, data, train_mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not hasattr(data, "y") or data.y is None:
            return None
        y = data.y
        if y.dim() >= 1 and y.size(0) != data.x.size(0):
            return None
        if y.dim() == 1:
            if (y < 0).any():
                valid_mask = y >= 0
                if train_mask is not None:
                    valid_mask = valid_mask & train_mask
                if valid_mask.sum() == 0:
                    return None
            num_classes = int(y.max().item()) + 1 if y.numel() > 0 else 0
            if num_classes <= 0:
                return None
            one_hot = F.one_hot(y.clamp_min(0).long(), num_classes=num_classes).float()
            return one_hot.to(self.device)
        if y.dim() == 2:
            return y.float().to(self.device)
        return None

    def train(self):
        self.preprompt.eval()
        for client_id in range(self.args.num_clients):
            retriever, use_label_rag = self._build_retriever(self.clients[client_id].task)
            adapter = RAGraphAdapter(
                base_model=self.clients[client_id].task.model,
                retriever=retriever,
                label_weight=self.args.ragraph_label_weight,
                use_label_rag=use_label_rag,
                input_dim=self.clients[client_id].task.num_feats,
                feature_fuse_alpha=self.args.ragraph_feature_fuse_alpha,
            ).to(self.device)
            self.clients[client_id].task.model = adapter
            self.clients[client_id].task.optim = self.clients[client_id].task.default_optim(
                adapter.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay,
            )
        super().train()
