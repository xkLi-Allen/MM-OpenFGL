import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.mhpfedhn.mhpfedhn_config import config
from mm_openfgl.flcore.mhpfedhn._utils import (
    build_param_metadata,
    apply_flat_to_named_params,
    flatten_named_params,
)
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.task.link_pred import compute_edge_logits
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise


class MHPFedHNClient(BaseClient):
    """
    Client-side MH-pFedHN/MH-pFedHNGD adaptation.
    Receives generated parameters, trains locally, and uploads flattened parameters.
    Optionally performs global-model distillation.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device, use_global=None):
        super(MHPFedHNClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device, personalized=True
        )
        self.param_metadata = build_param_metadata(list(self.task.model.named_parameters()))
        self.param_count = sum(numel for _, _, numel in self.param_metadata)
        self.use_global = config.get("use_global", False) if use_global is None else use_global
        self.global_model = None
        self.global_metadata = None
        self.global_optim = None
        local_lr = config.get("local_lr", None)
        local_wd = config.get("local_weight_decay", None)
        if local_lr is not None:
            for group in self.task.optim.param_groups:
                group["lr"] = float(local_lr)
                if local_wd is not None:
                    group["weight_decay"] = float(local_wd)
        if self.use_global:
            self._init_global_model()

    def _init_global_model(self):
        global_model_name = config.get("global_model_name")
        temp_args = self.args
        if global_model_name:
            temp_args = deepcopy(self.args)
            temp_args.model = [global_model_name]
            temp_args.hid_dim = config.get("global_hid_dim", self.args.hid_dim)
            temp_args.num_layers = config.get("global_num_layers", self.args.num_layers)
        self.global_model = load_node_edge_level_default_model(
            temp_args,
            input_dim=self.task.num_feats,
            output_dim=self.task.num_global_classes,
            v_feat_dim=self.task.data.v_dim,
            t_feat_dim=self.task.data.t_dim,
            device=self.device,
            num_nodes=self.task.num_samples,
            client_id=self.client_id,
        ).to(self.device)
        self.global_metadata = build_param_metadata(list(self.global_model.named_parameters()))
        self.global_optim = torch.optim.Adam(
            self.global_model.parameters(),
            lr=config.get("global_lr", self.args.lr),
            weight_decay=self.args.weight_decay,
        )

    def _load_personalized(self):
        server_msg = self.message_pool.get("server", {})
        flat = server_msg.get(f"personalized_flat_{self.client_id}")
        if flat is None:
            return
        flat = torch.as_tensor(flat, device=self.device, dtype=self.task.model.parameters().__next__().dtype)
        with torch.no_grad():
            apply_flat_to_named_params(self.task.model.named_parameters(), flat)

    def _load_global(self):
        if not self.use_global or self.global_model is None:
            return
        server_msg = self.message_pool.get("server", {})
        flat = server_msg.get("global_flat")
        if flat is None:
            return
        flat = torch.as_tensor(flat, device=self.device, dtype=self.task.model.parameters().__next__().dtype)
        with torch.no_grad():
            apply_flat_to_named_params(self.global_model.named_parameters(), flat)

    def _train_global_model(self):
        if not self.use_global or self.global_model is None:
            return None
        self.global_model.train()
        if self.args.task == "link_pred":
            splitted = self.task.splitted_data
            data = splitted["forward_data"]
            train_mask = splitted["merged_edge_train_mask"]
            labels = splitted["merged_edge_label"]
            for _ in range(config.get("global_epochs", 1)):
                self.global_optim.zero_grad()
                _, node_emb, _, _ = self.global_model.forward(data)
                edge_logits = compute_edge_logits(node_emb, splitted["merged_edge_index"])
                loss = nn.BCEWithLogitsLoss()(edge_logits[train_mask], labels[train_mask].float())
                loss.backward()
                self.global_optim.step()
        elif self.args.task == "modal_match":
            splitted = self.task.processed_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            for _ in range(config.get("global_epochs", 1)):
                self.global_optim.zero_grad()
                _, _, v_emb, t_emb = self.global_model.forward(data)
                loss, _, _ = self.task.loss_fn(v_emb, t_emb, train_mask)
                loss.backward()
                self.global_optim.step()
        else:
            splitted = self.task.processed_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            ce_loss = nn.CrossEntropyLoss()
            for _ in range(config.get("global_epochs", 1)):
                self.global_optim.zero_grad()
                logits, _, _, _ = self.global_model.forward(data)
                loss = ce_loss(logits[train_mask], data.y[train_mask])
                loss.backward()
                self.global_optim.step()

        return flatten_named_params(list(self.global_model.named_parameters()), device=self.device).detach().cpu()

    def _distill_train(self):
        if not self.use_global or self.global_model is None:
            self.task.train()
            return

        self.task.model.train()
        self.global_model.eval()

        kd_weight = config.get("distill_weight", 0.1)
        temperature = config.get("distill_temperature", 10.0)
        local_epochs = config.get("local_epochs", None)
        if local_epochs is None:
            local_epochs = self.args.num_epochs

        if self.args.task == "link_pred":
            splitted = self.task.splitted_data
            data = splitted["forward_data"]
            train_mask = splitted["merged_edge_train_mask"]
            labels = splitted["merged_edge_label"]
            bce = nn.BCEWithLogitsLoss()
            for _ in range(local_epochs):
                self.task.optim.zero_grad()
                _, emb_s, _, _ = self.task.model.forward(data)
                edge_logits_s = compute_edge_logits(emb_s, splitted["merged_edge_index"])
                with torch.no_grad():
                    _, emb_t, _, _ = self.global_model.forward(data)
                    edge_logits_t = compute_edge_logits(emb_t, splitted["merged_edge_index"])
                loss_ce = bce(edge_logits_s[train_mask], labels[train_mask].float())
                loss_kd = F.mse_loss(edge_logits_s[train_mask], edge_logits_t[train_mask])
                loss = loss_ce + kd_weight * loss_kd
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        elif self.args.task == "modal_match":
            splitted = self.task.processed_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            for _ in range(local_epochs):
                self.task.optim.zero_grad()
                _, _, v_s, t_s = self.task.model.forward(data)
                with torch.no_grad():
                    _, _, v_t, t_t = self.global_model.forward(data)
                loss_ce, _, _ = self.task.loss_fn(v_s, t_s, train_mask)
                loss_kd = F.mse_loss(v_s, v_t) + F.mse_loss(t_s, t_t)
                loss = loss_ce + kd_weight * loss_kd
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()
        else:
            splitted = self.task.processed_data
            data = splitted["data"]
            train_mask = splitted["train_mask"]
            ce_loss = nn.CrossEntropyLoss()
            for _ in range(local_epochs):
                self.task.optim.zero_grad()
                logits_s, _, _, _ = self.task.model.forward(data)
                with torch.no_grad():
                    logits_t, _, _, _ = self.global_model.forward(data)
                loss_ce = ce_loss(logits_s[train_mask], data.y[train_mask])
                loss_kd = F.kl_div(
                    F.log_softmax(logits_s[train_mask] / temperature, dim=1),
                    F.softmax(logits_t[train_mask] / temperature, dim=1),
                    reduction="batchmean",
                ) * (temperature ** 2)
                loss = loss_ce + kd_weight * loss_kd
                loss.backward()
                if self.task.step_preprocess is not None:
                    self.task.step_preprocess()
                self.task.optim.step()

    def execute(self):
        self._load_personalized()
        self._load_global()

        base_flat = flatten_named_params(
            list(self.task.model.named_parameters()), device=self.device
        ).detach()

        global_flat = self._train_global_model() if self.use_global else None
        self._distill_train()

        flat_params = flatten_named_params(list(self.task.model.named_parameters()), device=self.device).detach().cpu()
        flat_delta = (flatten_named_params(list(self.task.model.named_parameters()), device=self.device).detach() - base_flat).cpu()

        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "param_count": self.param_count,
            "flat_params": flat_params,
            "flat_delta": flat_delta,
        }
        if self.use_global and global_flat is not None:
            self.message_pool[f"client_{self.client_id}"]["global_flat"] = global_flat

    def send_message(self):
        return


class MHPFedHNGDClient(MHPFedHNClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(MHPFedHNGDClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device, use_global=True
        )
