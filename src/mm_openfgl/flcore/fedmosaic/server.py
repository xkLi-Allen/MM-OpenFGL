import copy
import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedmosaic.fedmosaic_config import config
from mm_openfgl.flcore.fedmosaic._utils import cosine_similarity_matrix, softmax_weights, pad_or_project, copy_named_params
from mm_openfgl.flcore.fedmosaic.adapter import PQLogitAdapter


class FedMosaicServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedMosaicServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=True)
        self.aggregated_models = [copy.deepcopy(self.task.model) for _ in range(self.args.num_clients)]
        self.adapter_enabled = config["enable_adapter"]
        self.global_adapter = None
        self.aggregated_adapters = None
        if self.adapter_enabled:
            num_classes = getattr(self.task, "num_global_classes", None)
            if num_classes is None:
                self.adapter_enabled = False
            else:
                self.global_adapter = PQLogitAdapter(num_classes, config["adapter_rank"], config["adapter_seed"]).to(self.device)
                self.aggregated_adapters = [copy.deepcopy(self.global_adapter) for _ in range(self.args.num_clients)]

    def execute(self):
        sampled = self.message_pool["sampled_clients"]
        if not sampled:
            return
        grads = []
        valid_clients = []
        for client_id in sampled:
            grad = self.message_pool.get(f"client_{client_id}", {}).get("grad_vec", None)
            if grad is None:
                continue
            grad = pad_or_project(grad, config["grad_projection_dim"], config["grad_projection_seed"])
            grads.append(grad)
            valid_clients.append(client_id)
        if len(grads) < 2:
            weights = None
        else:
            sim = cosine_similarity_matrix(grads)
            weights = softmax_weights(sim, config["temperature"])

        for target_idx, target_client in enumerate(sampled):
            agg_weights = self._build_agg_weights(sampled, valid_clients, weights, target_client)
            self._aggregate_base_model(target_client, sampled, agg_weights)
            if self.adapter_enabled:
                self._aggregate_adapter(target_client, sampled, agg_weights)

    def _build_agg_weights(self, sampled, valid_clients, weights, target_client):
        if weights is None:
            return torch.ones(len(sampled), device=self.device) / len(sampled)
        if target_client in valid_clients:
            row_idx = valid_clients.index(target_client)
            base_weights = weights[row_idx]
        else:
            base_weights = torch.ones(len(valid_clients), device=self.device) / len(valid_clients)
        weight_map = {cid: base_weights[idx] for idx, cid in enumerate(valid_clients)}
        agg_weights = torch.tensor([weight_map.get(cid, 0.0) for cid in sampled], device=self.device)
        if agg_weights.sum() > 0:
            agg_weights = agg_weights / agg_weights.sum()
        else:
            agg_weights = torch.ones(len(sampled), device=self.device) / len(sampled)
        return agg_weights

    def _aggregate_base_model(self, target_client, sampled, agg_weights):
        for it, client_id in enumerate(sampled):
            local_params = self.message_pool[f"client_{client_id}"]["weight"]
            for ((_, local_param), (_, target_param)) in zip(local_params, self.aggregated_models[target_client].named_parameters()):
                if it == 0:
                    target_param.data.copy_(agg_weights[it] * local_param.data)
                else:
                    target_param.data.add_(agg_weights[it] * local_param.data)

    def _aggregate_adapter(self, target_client, sampled, agg_weights):
        for it, client_id in enumerate(sampled):
            local_adapter = self.message_pool[f"client_{client_id}"].get("local_adapter", None)
            if local_adapter is None:
                continue
            for ((_, local_param), (_, target_param)) in zip(local_adapter, self.aggregated_adapters[target_client].named_parameters()):
                if it == 0:
                    target_param.data.copy_(agg_weights[it] * local_param.data)
                else:
                    target_param.data.add_(agg_weights[it] * local_param.data)

    def send_message(self):
        if self.message_pool["round"] == 0:
            payload = {"weight": list(self.task.model.named_parameters())}
            if self.adapter_enabled:
                payload["global_adapter"] = list(self.global_adapter.named_parameters())
            self.message_pool["server"] = payload
            return
        self.message_pool["server"] = {}
        for client_id in self.message_pool["sampled_clients"]:
            self.message_pool["server"][f"personalized_{client_id}"] = list(self.aggregated_models[client_id].named_parameters())
            if self.adapter_enabled:
                self.message_pool["server"][f"personalized_adapter_{client_id}"] = list(self.aggregated_adapters[client_id].named_parameters())
