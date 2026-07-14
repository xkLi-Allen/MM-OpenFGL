import copy
from collections import OrderedDict
import torch
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedsheafhn.fedsheafhn_config import config
from mm_openfgl.flcore.fedsheafhn._utils import (
    flatten_named_params,
    build_param_metadata,
    unflatten_to_state_dict,
)
from mm_openfgl.flcore.fedsheafhn.models import SheafCollabEncoder, HyperNetwork


class FedSheafHNServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedSheafHNServer, self).__init__(
            args, global_data, data_dir, message_pool, device, personalized=True
        )
        self.personalized_models = [copy.deepcopy(self.task.model) for _ in range(self.args.num_clients)]
        self.param_metadata = build_param_metadata(list(self.task.model.named_parameters()))
        self.param_dim = sum(numel for _, _, numel in self.param_metadata)
        self.encoder = None
        self.hypernet = None
        self.optimizer = None

    def _init_models(self, input_dim):
        if self.encoder is not None and self.hypernet is not None:
            return
        self.encoder = SheafCollabEncoder(
            in_dim=input_dim,
            hidden_dim=config.get("sheaf_hidden_dim", 64),
            out_dim=config.get("sheaf_out_dim", input_dim),
            num_layers=config.get("sheaf_layers", 2),
            dropout=config.get("sheaf_dropout", 0.2),
        ).to(self.device)
        self.hypernet = HyperNetwork(
            in_dim=config.get("sheaf_out_dim", input_dim),
            hidden_dim=config.get("hn_hidden_dim", 128),
            out_dim=self.param_dim,
            dropout=config.get("hn_dropout", 0.3),
        ).to(self.device)
        params = list(self.encoder.parameters()) + list(self.hypernet.parameters())
        self.optimizer = torch.optim.Adam(params, lr=config.get("server_lr", 1e-3))

    def _collect_payloads(self):
        payloads = []
        for client_id in self.message_pool.get("sampled_clients", []):
            payload = self.message_pool.get(f"client_{client_id}")
            if payload is None:
                continue
            payloads.append((client_id, payload))
        return payloads

    def _aggregate_global_model(self, payloads):
        if not config.get("use_global_fedavg", True):
            return
        if not payloads:
            return
        total_samples = sum(payload["num_samples"] for _, payload in payloads)
        if total_samples <= 0:
            return
        aggregated = OrderedDict()
        for client_id, payload in payloads:
            weight = payload["num_samples"] / total_samples
            for name, param in payload["weight"]:
                if name not in aggregated:
                    aggregated[name] = param.detach().clone() * weight
                else:
                    aggregated[name] += param.detach().clone() * weight
        self.task.model.load_state_dict(aggregated, strict=False)

    def _build_full_edge_index(self, num_nodes):
        if num_nodes <= 1:
            return None
        row = torch.arange(num_nodes, device=self.device).repeat_interleave(num_nodes - 1)
        col = torch.cat(
            [
                torch.cat(
                    [torch.arange(i, device=self.device), torch.arange(i + 1, num_nodes, device=self.device)]
                )
                for i in range(num_nodes)
            ]
        )
        edge_index = torch.stack([row, col], dim=0)
        return edge_index

    def _update_personalized_models(self, client_ids, predicted_params):
        for idx, client_id in enumerate(client_ids):
            state = unflatten_to_state_dict(predicted_params[idx], self.param_metadata, device=self.device)
            self.personalized_models[client_id].load_state_dict(state, strict=False)

    def execute(self):
        payloads = self._collect_payloads()
        if not payloads:
            return

        client_ids = [cid for cid, _ in payloads]
        embeddings = torch.stack(
            [payload["functional_embedding"].to(self.device) for _, payload in payloads], dim=0
        )
        if config.get("normalize_embedding", True):
            embeddings = F.normalize(embeddings, dim=1)
        self._init_models(embeddings.size(1))

        edge_index = self._build_full_edge_index(embeddings.size(0))
        updated = self.encoder(embeddings, edge_index=edge_index, edge_self_loop=config.get("edge_self_loop", True))
        predicted = self.hypernet(updated)

        global_flat = flatten_named_params(list(self.task.model.named_parameters()), device=self.device)

        targets = torch.stack(
            [
                flatten_named_params(payload["weight"], device=self.device)
                for _, payload in payloads
            ],
            dim=0,
        )

        if config.get("use_delta", True):
            targets = targets - global_flat

        loss = F.mse_loss(predicted, targets) * config.get("loss_weight", 1.0)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if config.get("use_delta", True):
            predicted = predicted + global_flat

        blend_alpha = config.get("blend_alpha", 0.0)
        if blend_alpha > 0:
            blended_params = []
            for idx, (_, payload) in enumerate(payloads):
                client_flat = flatten_named_params(payload["weight"], device=self.device)
                blended = (1.0 - blend_alpha) * client_flat + blend_alpha * predicted[idx]
                blended_params.append(blended)
            predicted = torch.stack(blended_params, dim=0)

        self._update_personalized_models(client_ids, predicted.detach())
        self._aggregate_global_model(payloads)

    def send_message(self):
        if self.message_pool.get("round", 0) < config.get("warmup_rounds", 0):
            self.message_pool["server"] = {
                "weight": list(self.task.model.named_parameters())
            }
            return

        self.message_pool["server"] = {}
        for client_id in self.message_pool.get("sampled_clients", []):
            self.message_pool["server"][f"personalized_{client_id}"] = list(
                self.personalized_models[client_id].named_parameters()
            )
