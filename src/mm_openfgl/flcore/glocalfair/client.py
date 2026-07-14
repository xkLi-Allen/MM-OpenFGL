import torch
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.glocalfair.glocalfair_config import config


class GLocalFairClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(GLocalFairClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self._lambda_fnr_hi = torch.tensor(config["lambda_init"], device=self.device)
        self._lambda_fnr_lo = torch.tensor(config["lambda_init"], device=self.device)
        self._lambda_fpr_hi = torch.tensor(config["lambda_init"], device=self.device)
        self._lambda_fpr_lo = torch.tensor(config["lambda_init"], device=self.device)
        self._warned_no_sensitive = False
        self._warned_unsupported = False

    def execute(self):
        with torch.no_grad():
            for ((_, local_param), (_, global_param)) in zip(
                self.task.model.named_parameters(),
                self.message_pool["server"]["weight"],
            ):
                local_param.data.copy_(global_param)

        if self._supports_local_fairness():
            self._train_with_fairness()
        else:
            if not self._warned_unsupported:
                print(
                    "[GLocalFair] Local fairness constraints are disabled for this task or label setting."
                )
                self._warned_unsupported = True
            self.task.train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
        }

    def _supports_local_fairness(self):
        if self.args.task != "node_cls":
            return False
        if not hasattr(self.task, "train_mask"):
            return False
        if not hasattr(self.task.data, "y"):
            return False
        if self.task.num_global_classes != 2:
            return False
        sensitive = self._get_sensitive_attr()
        return sensitive is not None

    def _get_sensitive_attr(self):
        data = self.task.data
        attr_key = config["sensitive_attr_key"]
        sensitive = getattr(data, attr_key, None)
        if sensitive is None:
            if hasattr(data, "x") and data.x is not None:
                idx = config.get("sensitive_attr_index", None)
                if idx is not None and data.x.size(1) > idx:
                    sensitive = data.x[:, idx]
        if sensitive is None:
            if not self._warned_no_sensitive:
                print(
                    "[GLocalFair] Missing sensitive attribute; local fairness constraints will be skipped."
                )
                self._warned_no_sensitive = True
            return None
        sensitive = sensitive.detach().to(self.device)
        if sensitive.dim() > 1:
            sensitive = sensitive[:, 0]
        if config.get("sensitive_attr_num_groups", 2) == 2:
            threshold = config.get("sensitive_attr_threshold", 0.5)
            sensitive = (sensitive.float() > threshold).long()
        else:
            sensitive = sensitive.long()
        return sensitive

    def _train_with_fairness(self):
        data = self.task.processed_data.get("data", None)
        if data is None:
            data = self.task.data

        train_mask = self.task.train_mask
        if config["constraint_mask"] == "val" and hasattr(self.task, "val_mask"):
            constraint_mask = self.task.val_mask
            if constraint_mask.sum().item() == 0:
                constraint_mask = train_mask
        else:
            constraint_mask = train_mask

        sensitive = self._get_sensitive_attr()
        if sensitive is None:
            self.task.train()
            return

        self.task.model.train()
        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            logits, embedding, _, _ = self._forward(data)
            loss_main = self.task.loss_fn(embedding, logits, data.y, train_mask)
            fairness_penalty = self._fairness_penalty(
                logits, data.y, sensitive, constraint_mask
            )
            loss = loss_main + config["fairness_weight"] * fairness_penalty
            loss.backward()
            if self.task.step_preprocess is not None:
                self.task.step_preprocess()
            self.task.optim.step()

    def _forward(self, data):
        if hasattr(self.task, "_forward"):
            return self.task._forward(data)
        output = self.task.model.forward(data)
        if len(output) == 4:
            return output
        return output[0], output[1], output[2], output[3]

    def _fairness_penalty(self, logits, labels, sensitive, mask):
        probs = self._positive_probs(logits)
        labels = labels[mask]
        probs = probs[mask]
        sensitive = sensitive[mask]
        if labels.numel() == 0:
            return torch.tensor(0.0, device=self.device)

        groups = torch.unique(sensitive)
        if groups.numel() <= 1:
            return torch.tensor(0.0, device=self.device)

        fnr_list = []
        fpr_list = []
        overall_fnr, overall_fpr = self._compute_rates(probs, labels)
        for g in groups:
            group_mask = sensitive == g
            group_probs = probs[group_mask]
            group_labels = labels[group_mask]
            fnr_g, fpr_g = self._compute_rates(group_probs, group_labels)
            fnr_list.append(fnr_g)
            fpr_list.append(fpr_g)

        fnr_max = torch.stack(fnr_list).max()
        fnr_min = torch.stack(fnr_list).min()
        fpr_max = torch.stack(fpr_list).max()
        fpr_min = torch.stack(fpr_list).min()

        tau_fnr = config["tau_fnr"]
        tau_fpr = config["tau_fpr"]

        fnr_hi = torch.relu(fnr_max - overall_fnr - tau_fnr * overall_fnr)
        fnr_lo = torch.relu(overall_fnr - fnr_min - tau_fnr * overall_fnr)
        fpr_hi = torch.relu(fpr_max - overall_fpr - tau_fpr * overall_fpr)
        fpr_lo = torch.relu(overall_fpr - fpr_min - tau_fpr * overall_fpr)

        self._update_lambdas(fnr_hi, fnr_lo, fpr_hi, fpr_lo)

        penalty = (
            self._lambda_fnr_hi * fnr_hi
            + self._lambda_fnr_lo * fnr_lo
            + self._lambda_fpr_hi * fpr_hi
            + self._lambda_fpr_lo * fpr_lo
        )
        return penalty

    def _compute_rates(self, probs, labels):
        eps = 1e-8
        pos_mask = labels == 1
        neg_mask = labels == 0
        if pos_mask.any():
            fnr = (1.0 - probs[pos_mask]).mean()
        else:
            fnr = torch.tensor(0.0, device=self.device)
        if neg_mask.any():
            fpr = probs[neg_mask].mean()
        else:
            fpr = torch.tensor(0.0, device=self.device)
        return fnr + eps, fpr + eps

    def _positive_probs(self, logits):
        if logits.dim() == 1:
            return torch.sigmoid(logits)
        return F.softmax(logits, dim=1)[:, 1]

    def _update_lambdas(self, fnr_hi, fnr_lo, fpr_hi, fpr_lo):
        lr = config["lambda_lr"]
        max_val = config["lambda_max"]
        with torch.no_grad():
            self._lambda_fnr_hi = torch.clamp(
                self._lambda_fnr_hi + lr * fnr_hi.detach(), 0.0, max_val
            )
            self._lambda_fnr_lo = torch.clamp(
                self._lambda_fnr_lo + lr * fnr_lo.detach(), 0.0, max_val
            )
            self._lambda_fpr_hi = torch.clamp(
                self._lambda_fpr_hi + lr * fpr_hi.detach(), 0.0, max_val
            )
            self._lambda_fpr_lo = torch.clamp(
                self._lambda_fpr_lo + lr * fpr_lo.detach(), 0.0, max_val
            )
