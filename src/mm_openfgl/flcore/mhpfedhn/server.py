import math
import torch
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.mhpfedhn.mhpfedhn_config import config
from mm_openfgl.flcore.mhpfedhn.models import MultiHeadHyperNetwork
from mm_openfgl.flcore.mhpfedhn._utils import flatten_named_params
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model


class MHPFedHNServer(BaseServer):
    """
    Server-side MH-pFedHN/MH-pFedHNGD adaptation.
    Generates client-specific parameters via a multi-head hypernetwork and updates
    hypernetwork + client embeddings using client-uploaded parameters.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device, use_global=None):
        super(MHPFedHNServer, self).__init__(
            args, global_data, data_dir, message_pool, device, personalized=True
        )
        self.embed_dim = config.get("embed_dim", 64)
        self.embed_init_std = config.get("embed_init_std", 0.02)
        self.hn_out_dim = config.get("hn_out_dim", 3072)
        self.use_sample_weight = config.get("use_sample_weight", True)
        self.loss_weight = config.get("loss_weight", 1.0)
        self.head_share_mode = config.get("head_share_mode", "tau")
        self.warmup_rounds = config.get("warmup_rounds", 0)
        self.use_global = config.get("use_global", False) if use_global is None else use_global

        self.hypernet = MultiHeadHyperNetwork(
            emb_dim=self.embed_dim,
            hidden_dim=config.get("hn_hidden_dim", 128),
            out_dim=self.hn_out_dim,
            num_layers=config.get("hn_layers", 3),
            dropout=config.get("hn_dropout", 0.1),
        ).to(self.device)

        self.client_embeddings = torch.nn.ParameterDict()
        self.client_param_counts = {}
        self.client_tau = {}
        self.personalized_cache = {}

        self.global_embedding = None
        self.global_param_count = None
        self.global_flat_cache = None
        self.global_model_meta = None
        self._init_global_model()
        self._refresh_optimizer()

    def _init_global_model(self):
        if not self.use_global:
            return
        global_model_name = config.get("global_model_name")
        temp_args = self.args
        if global_model_name:
            temp_args = type(self.args)(**vars(self.args))
            temp_args.model = [global_model_name]
            temp_args.hid_dim = config.get("global_hid_dim", self.args.hid_dim)
            temp_args.num_layers = config.get("global_num_layers", self.args.num_layers)
        global_model = load_node_edge_level_default_model(
            temp_args,
            input_dim=self.task.num_feats,
            output_dim=self.task.num_global_classes,
            v_feat_dim=self.task.data.v_dim,
            t_feat_dim=self.task.data.t_dim,
            device=self.device,
            num_nodes=self.task.num_samples,
            client_id=None,
        ).to(self.device)
        self.global_param_count = sum(p.numel() for p in global_model.parameters())
        self.global_model_meta = list(global_model.named_parameters())
        tau_g = int(math.ceil(self.global_param_count / self.hn_out_dim))
        self.global_embedding = torch.nn.Parameter(
            torch.randn(tau_g, self.embed_dim, device=self.device) * self.embed_init_std
        )
        head_key = self._head_key(tau_g)
        self.hypernet.get_head(head_key)

    def _head_key(self, tau):
        if self.head_share_mode == "tau":
            return f"tau_{tau}"
        return f"tau_{tau}"

    def _ensure_client_embedding(self, client_id, param_count):
        key = str(client_id)
        if key in self.client_embeddings:
            return
        tau = int(math.ceil(param_count / self.hn_out_dim))
        head_key = self._head_key(tau)
        self.hypernet.get_head(head_key)
        self.client_embeddings[key] = torch.nn.Parameter(
            torch.randn(tau, self.embed_dim, device=self.device) * self.embed_init_std
        )
        self.client_param_counts[client_id] = param_count
        self.client_tau[client_id] = tau

    def _generate_flat(self, embedding, tau, param_count):
        head_key = self._head_key(tau)
        chunks = self.hypernet(embedding, head_key)
        flat = chunks.reshape(-1)
        if flat.numel() > param_count:
            flat = flat[:param_count]
        return flat

    def _generate_client_flat(self, client_id):
        key = str(client_id)
        if key not in self.client_embeddings:
            return None
        param_count = self.client_param_counts.get(client_id)
        if param_count is None:
            return None
        tau = self.client_tau[client_id]
        embedding = self.client_embeddings[key]
        return self._generate_flat(embedding, tau, param_count)

    def _generate_global_flat(self):
        if not self.use_global or self.global_embedding is None:
            return None
        tau = self.global_embedding.shape[0]
        return self._generate_flat(self.global_embedding, tau, self.global_param_count)

    def execute(self):
        payloads = []
        for client_id in self.message_pool.get("sampled_clients", []):
            payload = self.message_pool.get(f"client_{client_id}")
            if payload is None:
                continue
            param_count = payload.get("param_count")
            if param_count is None and payload.get("flat_params") is not None:
                param_count = int(payload["flat_params"].numel())
            if param_count is not None and client_id not in self.client_param_counts:
                self._ensure_client_embedding(client_id, param_count)
                self._refresh_optimizer()
            payloads.append((client_id, payload))

        if not payloads:
            return


        total_samples = sum(p["num_samples"] for _, p in payloads) if self.use_sample_weight else 1.0
        total_loss = None

        for client_id, payload in payloads:
            target = payload.get("flat_delta")
            if target is None:
                continue
            target = target.to(self.device)
            if client_id not in self.client_param_counts:
                continue
            generated = self._generate_client_flat(client_id)
            if generated is None:
                continue
            min_len = min(generated.numel(), target.numel())
            loss = F.mse_loss(generated[:min_len], target[:min_len])
            if self.use_sample_weight and total_samples > 0:
                loss = loss * (payload["num_samples"] / total_samples)
            total_loss = loss if total_loss is None else total_loss + loss

        if self.use_global:
            global_updates = []
            for _, payload in payloads:
                if payload.get("global_flat") is not None:
                    global_updates.append(payload["global_flat"].to(self.device))
            if global_updates:
                target_global = torch.mean(torch.stack(global_updates, dim=0), dim=0)
                generated_global = self._generate_global_flat()
                if generated_global is not None:
                    min_len = min(generated_global.numel(), target_global.numel())
                    global_loss = F.mse_loss(generated_global[:min_len], target_global[:min_len])
                    weighted_global = config.get("global_loss_weight", 1.0) * global_loss
                    total_loss = weighted_global if total_loss is None else total_loss + weighted_global

        if total_loss is None:
            return

        self.optimizer.zero_grad()
        (total_loss * self.loss_weight).backward()
        self.optimizer.step()

        with torch.no_grad():
            for client_id, _ in payloads:
                updated = self._generate_client_flat(client_id)
                if updated is None:
                    continue
                delta = updated.detach().cpu()
                clip_norm = config.get("delta_clip_norm", None)
                if clip_norm is not None and clip_norm > 0:
                    norm = torch.linalg.norm(delta)
                    if norm > clip_norm:
                        delta = delta * (clip_norm / (norm + 1e-12))
                delta_scale = config.get("delta_apply_scale", 1.0)
                if delta_scale is not None:
                    delta = delta * float(delta_scale)
                prev = self.personalized_cache.get(client_id)
                if prev is None:
                    payload = self.message_pool.get(f"client_{client_id}")
                    if payload and payload.get("flat_params") is not None:
                        self.personalized_cache[client_id] = payload["flat_params"].detach().cpu()
                    else:
                        self.personalized_cache[client_id] = delta
                else:
                    min_len = min(prev.numel(), delta.numel())
                    merged = prev.clone()
                    merged[:min_len] = prev[:min_len] + delta[:min_len]
                    self.personalized_cache[client_id] = merged
            if self.use_global:
                global_flat = self._generate_global_flat()
                if global_flat is not None:
                    self.global_flat_cache = global_flat.detach().cpu()

    def _refresh_optimizer(self):
        params = list(self.hypernet.parameters()) + list(self.client_embeddings.parameters())
        if self.use_global and self.global_embedding is not None:
            params.append(self.global_embedding)
        self.optimizer = torch.optim.Adam(
            params,
            lr=config.get("hn_lr", 2e-4),
        )

    def send_message(self):
        round_id = self.message_pool.get("round", 0)
        self.message_pool["server"] = {}

        if round_id < self.warmup_rounds:
            return

        if self.use_global and self.global_flat_cache is not None:
            self.message_pool["server"]["global_flat"] = self.global_flat_cache

        for client_id in self.message_pool.get("sampled_clients", []):
            if client_id in self.personalized_cache:
                self.message_pool["server"][f"personalized_flat_{client_id}"] = self.personalized_cache[client_id]


class MHPFedHNGDServer(MHPFedHNServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(MHPFedHNGDServer, self).__init__(
            args, global_data, data_dir, message_pool, device, use_global=True
        )
