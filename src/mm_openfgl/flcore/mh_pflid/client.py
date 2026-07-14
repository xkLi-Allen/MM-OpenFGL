

import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
from copy import deepcopy
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.task.link_pred import compute_edge_logits


# MH-pFlid-style weights adapted to our framework
config = {
    "lambda_l": 0.9,     # local CE weight in injection
    "lambda_m": 0.1,     # teacher/messenger CE weight in injection
    "lambda_con": 0.1,   # KL weight in distillation
    "max_loss2": 100.0,  # clamp for teacher CE
}


class MH_pFlidClient(BaseClient):
    """
    Adapted MH-pFlid client using our graph models.
    - Treat messenger as a teacher model built from our existing model zoo.
    - Stage 1 (Injection): freeze teacher, train student with CE(student) + lambda_m * CE(teacher), teacher CE clamped.
    - Stage 2 (Distillation): freeze student, train teacher with lambda_m * CE(teacher) + lambda_con * KL(teacher||student).
    - Communication: send compressed student updates (SVD like FedKD) to server; receive aggregated params and add to student.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(MH_pFlidClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        # Track last student params for delta-compression
        self.latest_local_student_para = {name: para.detach().cpu().numpy() for name, para in self.task.model.named_parameters()}

        # Build teacher (messenger) using our existing models. Allow heterogeneity via args.teacher_model (optional).
        temp_args = deepcopy(self.args)
        temp_args.num_layers = getattr(self.args, "teacher_num_layers", getattr(self.args, "num_layers", 12))
        if hasattr(self.args, "teacher_model") and self.args.teacher_model:
            temp_args.model = [self.args.teacher_model] if isinstance(self.args.teacher_model, str) else self.args.teacher_model
        self.task.teacher_model = load_node_edge_level_default_model(
            temp_args,
            input_dim=self.task.num_feats,
            output_dim=self.task.num_global_classes,
            v_feat_dim=self.task.data.v_dim,
            t_feat_dim=self.task.data.t_dim,
            device=self.device,
            num_nodes=self.task.num_samples,
            client_id=self.client_id,
        ).to(self.device)

        # Adapters for hetero embedding alignment (lazy init)
        self.adapters = nn.ModuleDict()

        # Single optimizer; we will freeze param groups per stage
        self.task.optim = self.task.default_optim([
            {"params": self.task.model.parameters(), "lr": self.args.lr, "weight_decay": self.args.weight_decay},
            {"params": self.task.teacher_model.parameters(), "lr": self.args.lr, "weight_decay": self.args.weight_decay},
        ])

    def execute(self):
        # Apply server aggregated update to student (FedKD-style)
        with torch.no_grad():
            if self.message_pool.get("server") and self.message_pool["server"].get("aggregated_para"):
                aggregated_para = self.message_pool["server"]["aggregated_para"]
                for name in aggregated_para:
                    if isinstance(aggregated_para[name], list) and len(aggregated_para[name]) == 3:
                        aggregated_para[name] = aggregated_para[name][0] * aggregated_para[name][1] @ aggregated_para[name][2]
                # Apply only when name exists and shape matches (hetero safe), converting to tensors
                state = self.task.model.state_dict()
                for name, delta in aggregated_para.items():
                    if name in state and state[name].shape == torch.as_tensor(delta).shape:
                        base_np = self.latest_local_student_para.get(name, None)
                        base = state[name] if base_np is None else torch.as_tensor(base_np, device=state[name].device, dtype=state[name].dtype)
                        delta_t = torch.as_tensor(delta, device=state[name].device, dtype=state[name].dtype)
                        state[name] = base + delta_t
                self.task.model.load_state_dict(state)
                self.latest_local_student_para = {
                    name: para.detach().cpu().numpy() for name, para in self.task.model.named_parameters()
                }

        # Stage 1: knowledge injection (train student only)
        self.knowledge_injection()
        # Stage 2: knowledge distillation (train teacher only)
        self.kd_train()

    def _get_split(self):
        # Use processed/splitted data prepared by task
        splitted = self.task.processed_data
        names = ["data", "train_mask", "val_mask", "test_mask"]
        for n in names:
            assert n in splitted
        return splitted

    def _align(self, tensor, target_dim, key):
        """Project tensor to target_dim if needed; lazy-create adapter for hetero models."""
        if tensor.size(-1) == target_dim:
            return tensor
        if key not in self.adapters:
            self.adapters[key] = nn.Linear(tensor.size(-1), target_dim, bias=True).to(self.device)
        return self.adapters[key](tensor)

    def knowledge_injection(self):
        ce_loss = nn.CrossEntropyLoss()
        bce_loss = nn.BCEWithLogitsLoss()
        # Freeze teacher
        for p in self.task.teacher_model.parameters():
            p.requires_grad = False
        for p in self.task.model.parameters():
            p.requires_grad = True

        self.task.model.train()
        self.task.teacher_model.eval()

        # Branch by task type
        if self.args.task == "link_pred":
            splitted = self.task.splitted_data
            data = splitted["forward_data"]
            train_mask = splitted["merged_edge_train_mask"]
            labels = splitted["merged_edge_label"]
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                node_logits_stu, node_emb_stu, _, _ = self.task.model.forward(data)
                edge_logits_stu = compute_edge_logits(node_emb_stu, splitted["merged_edge_index"])
                with torch.no_grad():
                    node_logits_tea, node_emb_tea, _, _ = self.task.teacher_model.forward(data)
                    edge_logits_tea = compute_edge_logits(node_emb_tea, splitted["merged_edge_index"])
                loss_local = bce_loss(edge_logits_stu[train_mask], labels[train_mask])
                loss_messenger = bce_loss(edge_logits_tea[train_mask], labels[train_mask])
                clamped_loss_messenger = torch.clamp(loss_messenger, max=config["max_loss2"])
                total_loss = config["lambda_l"] * loss_local + config["lambda_m"] * clamped_loss_messenger
                total_loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        elif self.args.task == "modal_match":
            splitted = self.task.splitted_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                _, emb_stu, v_emb_stu, t_emb_stu = self.task.model.forward(data)
                with torch.no_grad():
                    _, emb_tea, v_emb_tea, t_emb_tea = self.task.teacher_model.forward(data)
                    if v_emb_tea is not None and v_emb_stu is not None:
                        v_emb_tea = self._align(v_emb_tea, v_emb_stu.size(-1), "align_v")
                    if t_emb_tea is not None and t_emb_stu is not None:
                        t_emb_tea = self._align(t_emb_tea, t_emb_stu.size(-1), "align_t")
                loss_local, _, _ = self.task.loss_fn(v_emb_stu, t_emb_stu, train_mask)
                loss_messenger, _, _ = self.task.loss_fn(v_emb_tea, t_emb_tea, train_mask)
                clamped_loss_messenger = torch.clamp(loss_messenger, max=config["max_loss2"])
                total_loss = config["lambda_l"] * loss_local + config["lambda_m"] * clamped_loss_messenger
                total_loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        else:
            # Default: node classification
            splitted = self._get_split()
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                logits_stu, emb_stu, _, _ = self.task.model.forward(data)
                with torch.no_grad():
                    logits_tea, emb_tea, _, _ = self.task.teacher_model.forward(data)
                loss_local = ce_loss(logits_stu[train_mask], data.y[train_mask])
                loss_messenger = ce_loss(logits_tea[train_mask], data.y[train_mask])
                clamped_loss_messenger = torch.clamp(loss_messenger, max=config["max_loss2"])
                total_loss = config["lambda_l"] * loss_local + config["lambda_m"] * clamped_loss_messenger
                total_loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()

        # Refresh baseline student params for delta encoding
        self.latest_local_student_para = {
            name: para.detach().cpu().numpy() for name, para in self.task.model.named_parameters()
        }

    def kd_train(self):
        # Freeze student, train teacher only with distillation toward student
        ce_loss = nn.CrossEntropyLoss()
        bce_loss = nn.BCEWithLogitsLoss()
        kl_loss = nn.KLDivLoss(reduction="batchmean")

        for p in self.task.teacher_model.parameters():
            p.requires_grad = True
        for p in self.task.model.parameters():
            p.requires_grad = False

        self.task.teacher_model.train()
        self.task.model.eval()

        if self.args.task == "link_pred":
            splitted = self.task.splitted_data
            data = splitted["forward_data"]
            train_mask = splitted["merged_edge_train_mask"]
            labels = splitted["merged_edge_label"]
            mse_loss = nn.MSELoss()
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                with torch.no_grad():
                    node_logits_stu, node_emb_stu, _, _ = self.task.model.forward(data)
                    edge_logits_stu = compute_edge_logits(node_emb_stu, splitted["merged_edge_index"])
                node_logits_tea, node_emb_tea, _, _ = self.task.teacher_model.forward(data)
                edge_logits_tea = compute_edge_logits(node_emb_tea, splitted["merged_edge_index"])
                loss_ce_t = bce_loss(edge_logits_tea[train_mask], labels[train_mask])
                # Build pseudo 2-class logits for KL
                s = edge_logits_stu.unsqueeze(-1)
                t = edge_logits_tea.unsqueeze(-1)
                ps = torch.sigmoid(s)
                pt = torch.sigmoid(t)
                s_2c = torch.cat([1.0 - ps, ps], dim=-1)
                t_2c = torch.cat([1.0 - pt, pt], dim=-1)
                loss_kl = kl_loss(torch.log(t_2c[train_mask] + 1e-8), s_2c[train_mask])
                loss_mse = mse_loss(node_emb_tea, node_emb_stu)
                loss = config["lambda_m"] * loss_ce_t + config["lambda_con"] * (loss_kl + loss_mse)
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        elif self.args.task == "modal_match":
            splitted = self.task.splitted_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            mse_loss = nn.MSELoss()
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                with torch.no_grad():
                    _, emb_stu, v_emb_stu, t_emb_stu = self.task.model.forward(data)
                _, emb_tea, v_emb_tea, t_emb_tea = self.task.teacher_model.forward(data)
                if v_emb_tea is not None and v_emb_stu is not None:
                    v_emb_tea = self._align(v_emb_tea, v_emb_stu.size(-1), "align_v")
                if t_emb_tea is not None and t_emb_stu is not None:
                    t_emb_tea = self._align(t_emb_tea, t_emb_stu.size(-1), "align_t")
                loss_ce_t, _, _ = self.task.loss_fn(v_emb_tea, t_emb_tea, train_mask)
                loss_mse_parts = []
                if v_emb_tea is not None and v_emb_stu is not None:
                    loss_mse_parts.append(mse_loss(v_emb_tea, v_emb_stu))
                if t_emb_tea is not None and t_emb_stu is not None:
                    loss_mse_parts.append(mse_loss(t_emb_tea, t_emb_stu))
                loss_mse = sum(loss_mse_parts) if loss_mse_parts else torch.zeros(1, device=self.device)
                loss = config["lambda_m"] * loss_ce_t + config["lambda_con"] * loss_mse
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        else:
            # Default node classification distillation
            splitted = self._get_split()
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            mse_loss = nn.MSELoss()
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                with torch.no_grad():
                    logits_stu, emb_stu, _, _ = self.task.model.forward(data)
                logits_tea, emb_tea, _, _ = self.task.teacher_model.forward(data)
                loss_ce_t = ce_loss(logits_tea[train_mask], data.y[train_mask])
                loss_kl = kl_loss(
                    F.log_softmax(logits_tea[train_mask], dim=1),
                    F.softmax(logits_stu[train_mask], dim=1),
                )
                loss_mse = mse_loss(emb_tea, emb_stu)
                loss = config["lambda_m"] * loss_ce_t + config["lambda_con"] * (loss_kl + loss_mse)
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()

    def send_message(self):
        # Send compressed student updates (FedKD-style SVD compression)
        energy = getattr(self.args, "tmin", 0.0) + ((1 + self.message_pool["round"]) / self.args.num_rounds) * (
            getattr(self.args, "tmax", 1.0) - getattr(self.args, "tmin", 0.0)
        )
        student_update = {}
        compressed_student_update = {}
        for name in self.latest_local_student_para:
            student_update[name] = (
                self.task.model.state_dict()[name].detach().cpu().numpy() - self.latest_local_student_para[name]
            )
            if len(student_update[name].shape) > 1 and "embeddings" not in name:
                u, sigma, v = np.linalg.svd(student_update[name], full_matrices=False)
                if np.sum(np.square(sigma)) == 0:
                    compressed_student_update[name] = student_update[name]
                else:
                    threshold = 0
                    for singular_value_num in range(len(sigma)):
                        if np.sum(np.square(sigma[:singular_value_num])) > energy * np.sum(np.square(sigma)):
                            threshold = singular_value_num
                            break
                    u = u[:, :threshold]
                    sigma = sigma[:threshold]
                    v = v[:threshold, :]
                    compressed_student_update[name] = [u, sigma, v]
            elif "embeddings" not in name:
                compressed_student_update[name] = student_update[name]

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "compressed_update": compressed_student_update,
        }