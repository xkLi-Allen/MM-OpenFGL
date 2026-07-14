import os
import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.flcore.anygraph.anygraph_config import config as anygraph_config
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients


class AnyGraphExpert(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, input_dim),
            nn.LayerNorm(input_dim),
        )

    def forward(self, x):
        return self.net(x)


class AnyGraphRouter(nn.Module):
    def __init__(self, num_experts, sig_dim, temperature, momentum):
        super().__init__()
        self.num_experts = num_experts
        self.sig_dim = sig_dim
        self.temperature = max(temperature, 1e-6)
        self.momentum = momentum
        self.prototypes = nn.Parameter(torch.randn(num_experts, sig_dim))

    def assign(self, signature):
        logits = self._similarity(signature)
        return int(torch.argmax(logits, dim=-1).item())

    def update_prototypes(self, assignments, signatures):
        if len(assignments) == 0:
            return
        with torch.no_grad():
            for expert_id in range(self.num_experts):
                mask = assignments == expert_id
                if mask.any():
                    mean_sig = signatures[mask].mean(dim=0)
                    self.prototypes[expert_id].mul_(1.0 - self.momentum).add_(self.momentum * mean_sig)

    def _similarity(self, signature):
        sig = F.normalize(signature, dim=-1)
        proto = F.normalize(self.prototypes, dim=-1)
        return (sig @ proto.t()) / self.temperature


class AnyGraphModelWrapper(nn.Module):
    def __init__(self, base_model, expert):
        super().__init__()
        self.base_model = base_model
        self.expert = expert

    def forward(self, data):
        data = self._apply_expert(data)
        return self.base_model(data)

    def _apply_expert(self, data):
        if hasattr(data, "clone"):
            data = data.clone()
        else:
            data = copy.deepcopy(data)
        data.x = self.expert(data.x)
        return data


class AnyGraphTrainer(FGLTrainer):
    def __init__(self, args):
        self._override_fl_algo = False
        if getattr(args, "fl_algorithm", None) == "anygraph":
            args.fl_algorithm = "fedavg"
            self._override_fl_algo = True
        super().__init__(args)
        if self._override_fl_algo:
            print("[AnyGraph] fl_algorithm=anygraph is mapped to fedavg for the trainer pipeline.")
        self._apply_anygraph_config()

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")
        self._init_anygraph_modules()

        if os.path.exists(os.path.join(self.model_path, "anygraph_base.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

    def _apply_anygraph_config(self):
        for key, value in anygraph_config.items():
            arg_key = f"anygraph_{key}"
            if not hasattr(self.args, arg_key):
                setattr(self.args, arg_key, value)

    def _init_anygraph_modules(self):
        feat_dim = self.server.task.num_feats
        self.experts = nn.ModuleList(
            [AnyGraphExpert(feat_dim, self.args.anygraph_expert_hidden_dim, self.args.dropout).to(self.device)
             for _ in range(self.args.anygraph_num_experts)]
        )
        self.router = AnyGraphRouter(
            num_experts=self.args.anygraph_num_experts,
            sig_dim=6,
            temperature=self.args.anygraph_router_temperature,
            momentum=self.args.anygraph_router_momentum,
        ).to(self.device)

    def _load_pretrained_model(self, path):
        base_path = os.path.join(path, "anygraph_base.pth")
        expert_path = os.path.join(path, "anygraph_experts.pth")
        router_path = os.path.join(path, "anygraph_router.pth")

        checkpoint = torch.load(base_path, map_location="cpu")
        self.server.task.model.load_state_dict(checkpoint)

        expert_state = torch.load(expert_path, map_location="cpu")
        self.experts.load_state_dict(expert_state)

        router_state = torch.load(router_path, map_location="cpu")
        self.router.load_state_dict(router_state)

    def _save_pretrained_model(self, path):
        torch.save(self.server.task.model.state_dict(), os.path.join(path, "anygraph_base.pth"))
        torch.save(self.experts.state_dict(), os.path.join(path, "anygraph_experts.pth"))
        torch.save(self.router.state_dict(), os.path.join(path, "anygraph_router.pth"))

    def _get_anygraph_data(self, task):
        if hasattr(task, "processed_data") and task.processed_data is not None:
            return task.processed_data
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict) and "data" in task.splitted_data:
            return task.splitted_data
        raise AttributeError("Task has no processed_data or splitted_data for AnyGraph.")

    def _graph_signature(self, data):
        x = data.x
        edge_index = data.edge_index
        num_nodes = x.shape[0]

        degrees = torch.bincount(edge_index[0], minlength=num_nodes).float()
        deg_mean = degrees.mean()
        deg_std = degrees.std()
        feat_mean = x.mean()
        feat_std = x.std()
        feat_norm = x.norm(dim=1)
        feat_norm_mean = feat_norm.mean()
        feat_norm_std = feat_norm.std()
        signature = torch.stack([deg_mean, deg_std, feat_mean, feat_std, feat_norm_mean, feat_norm_std], dim=0)
        return signature

    def _assign_experts(self, client_ids, update_router=True):
        signatures = []
        assignments = []
        for client_id in client_ids:
            data = self._get_anygraph_data(self.clients[client_id].task)["data"]
            signatures.append(self._graph_signature(data).to(self.device))
        signatures = torch.stack(signatures, dim=0)
        for sig in signatures:
            assignments.append(self.router.assign(sig))
        assignments = torch.tensor(assignments, device=self.device)
        if update_router:
            self.router.update_prototypes(assignments, signatures)
        return assignments, signatures

    def _edge_contrastive_loss(self, embeddings, edge_index, mask, num_pos, num_neg):
        device = embeddings.device
        num_nodes = embeddings.size(0)
        edge_index = edge_index.t().long()

        if mask is not None:
            mask = mask.bool()
            edge_mask = mask[edge_index[:, 0]] & mask[edge_index[:, 1]]
            edge_index = edge_index[edge_mask]

        if edge_index.numel() == 0:
            return torch.tensor(0.0, device=device)

        num_pos = min(num_pos, edge_index.size(0))
        perm = torch.randperm(edge_index.size(0), device=device)[:num_pos]
        pos_pairs = edge_index[perm]

        if mask is not None:
            candidate = torch.where(mask)[0]
            neg_src = candidate[torch.randint(0, candidate.numel(), (num_neg,), device=device)]
            neg_dst = candidate[torch.randint(0, candidate.numel(), (num_neg,), device=device)]
        else:
            neg_src = torch.randint(0, num_nodes, (num_neg,), device=device)
            neg_dst = torch.randint(0, num_nodes, (num_neg,), device=device)

        pos_score = (embeddings[pos_pairs[:, 0]] * embeddings[pos_pairs[:, 1]]).sum(dim=-1)
        neg_score = (embeddings[neg_src] * embeddings[neg_dst]).sum(dim=-1)

        pos_loss = F.binary_cross_entropy_with_logits(pos_score, torch.ones_like(pos_score))
        neg_loss = F.binary_cross_entropy_with_logits(neg_score, torch.zeros_like(neg_score))
        return pos_loss + neg_loss

    def _feature_alignment_loss(self, projected_x, raw_x, mask):
        if mask is None:
            return torch.tensor(0.0, device=projected_x.device)
        mask = mask.bool()
        if mask.sum() == 0:
            return torch.tensor(0.0, device=projected_x.device)
        proj = F.normalize(projected_x[mask], dim=-1)
        raw = F.normalize(raw_x[mask], dim=-1)
        return F.mse_loss(proj, raw)

    def _local_pretrain(self, client_id, expert_id):
        task = self.clients[client_id].task
        data_bundle = self._get_anygraph_data(task)
        data = data_bundle["data"]
        train_mask = data_bundle.get("train_mask", None)

        model = task.model
        expert = self.experts[expert_id]
        model.train()
        expert.train()

        optimizer = task.default_optim(
            list(model.parameters()) + list(expert.parameters()),
            lr=self.args.anygraph_pretrain_lr,
            weight_decay=self.args.anygraph_pretrain_weight_decay,
        )

        total_loss = 0.0
        for _ in range(self.args.anygraph_local_pretrain_epochs):
            optimizer.zero_grad()
            projected_x = expert(data.x)
            if hasattr(data, "clone"):
                local_data = data.clone()
            else:
                local_data = copy.deepcopy(data)
            local_data.x = projected_x

            _, embeddings, _, _ = model(local_data)
            edge_loss = self._edge_contrastive_loss(
                embeddings,
                local_data.edge_index,
                train_mask,
                self.args.anygraph_edge_samples,
                self.args.anygraph_neg_samples,
            )
            feat_loss = self._feature_alignment_loss(projected_x, data.x, train_mask)
            loss = self.args.anygraph_edge_loss_weight * edge_loss + self.args.anygraph_feat_align_weight * feat_loss

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        return total_loss / max(self.args.anygraph_local_pretrain_epochs, 1)

    def pretrain(self):
        best_metric = float("inf")
        best_state = None
        best_experts = None
        best_router = None

        for round_id in range(self.args.num_pretrain_epochs):
            sampled_clients = sorted(
                random.sample(list(range(self.args.num_clients)), int(self.args.num_clients * self.args.client_frac))
            )
            print(f"pretrain round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients

            assignments, _ = self._assign_experts(sampled_clients, update_router=True)
            base_expert_states = {idx: copy.deepcopy(self.experts[idx].state_dict()) for idx in range(self.args.anygraph_num_experts)}

            self.server.send_message()
            expert_updates = {idx: [] for idx in range(self.args.anygraph_num_experts)}
            for pos, client_id in enumerate(sampled_clients):
                with torch.no_grad():
                    for ((_, local_param), (_, global_param)) in zip(
                        self.clients[client_id].task.model.named_parameters(),
                        self.message_pool["server"]["weight"],
                    ):
                        local_param.data.copy_(global_param)

                expert_id = int(assignments[pos].item())
                self.experts[expert_id].load_state_dict(base_expert_states[expert_id])
                loss = self._local_pretrain(client_id, expert_id)
                self.clients[client_id].send_message()

                expert_updates[expert_id].append(
                    (self.clients[client_id].task.num_samples, copy.deepcopy(self.experts[expert_id].state_dict()))
                )
                print(f"client {client_id} expert {expert_id} loss {loss:.4f}")

            self.server.execute()
            self._aggregate_experts(expert_updates)

            metric = self.evaluate_pretrain()
            if metric < best_metric:
                best_metric = metric
                best_state = copy.deepcopy(self.server.task.model.state_dict())
                best_experts = copy.deepcopy(self.experts.state_dict())
                best_router = copy.deepcopy(self.router.state_dict())
                self._save_pretrained_model(self.model_path)

        if best_state is not None:
            self.server.task.model.load_state_dict(best_state)
        if best_experts is not None:
            self.experts.load_state_dict(best_experts)
        if best_router is not None:
            self.router.load_state_dict(best_router)

    def _aggregate_experts(self, expert_updates):
        for expert_id, updates in expert_updates.items():
            if len(updates) == 0:
                continue
            total_samples = sum([item[0] for item in updates])
            merged = None
            for num_samples, state in updates:
                weight = num_samples / total_samples
                if merged is None:
                    merged = {k: v.clone().mul_(weight) for k, v in state.items()}
                else:
                    for k, v in state.items():
                        merged[k].add_(v * weight)
            self.experts[expert_id].load_state_dict(merged)

    def evaluate_pretrain(self):
        total_samples = 0
        total_loss = 0.0
        self.server.task.model.eval()
        for client_id in range(self.args.num_clients):
            data_bundle = self._get_anygraph_data(self.clients[client_id].task)
            data = data_bundle["data"]
            val_mask = data_bundle.get("val_mask", None)

            signature = self._graph_signature(data).to(self.device)
            expert_id = self.router.assign(signature)
            expert = self.experts[expert_id]
            expert.eval()

            with torch.no_grad():
                projected_x = expert(data.x)
                if hasattr(data, "clone"):
                    local_data = data.clone()
                else:
                    local_data = copy.deepcopy(data)
                local_data.x = projected_x
                _, embeddings, _, _ = self.server.task.model(local_data)
                loss = self._edge_contrastive_loss(
                    embeddings,
                    local_data.edge_index,
                    val_mask,
                    self.args.anygraph_edge_samples,
                    self.args.anygraph_neg_samples,
                )

            num_samples = self.clients[client_id].task.num_samples
            total_samples += num_samples
            total_loss += loss.item() * num_samples

        avg_loss = total_loss / max(total_samples, 1)
        print(f"AnyGraph Pretrain Loss: {avg_loss:.4f}")
        return avg_loss

    def train(self):
        all_clients = list(range(self.args.num_clients))
        assignments, _ = self._assign_experts(all_clients, update_router=False)
        for pos, client_id in enumerate(all_clients):
            expert_id = int(assignments[pos].item())
            finetune_expert = copy.deepcopy(self.experts[expert_id]).to(self.device)
            wrapper = AnyGraphModelWrapper(self.clients[client_id].task.model, finetune_expert)
            self.clients[client_id].task.model = wrapper
            self.clients[client_id].task.optim = torch.optim.Adam(
                wrapper.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay,
            )
        super().train()
