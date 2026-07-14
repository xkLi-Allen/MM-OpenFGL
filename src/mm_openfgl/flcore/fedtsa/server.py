import copy
import math
import torch
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedtsa.fedtsa_config import get_param
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model


class FedTSAServer(BaseServer):
    """
    FedTSA server implementation with two-stage aggregation.

    Stage 1: cluster-wise aggregation for homogeneous models.
    Stage 2: DML across cluster models using synthetic data (server-side).
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedTSAServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=True)
        self.cluster_map = {}
        self.cluster_rates = []
        self.cluster_models = []
        self.cluster_optimizers = []
        self.round_last_clustered = -1

    def _build_cluster_models(self, rates):
        self.cluster_models = []
        self.cluster_optimizers = []
        for rate in rates:
            hid_dim = max(1, int(self.args.hid_dim * rate))
            temp_args = copy.deepcopy(self.args)
            temp_args.hid_dim = hid_dim
            model = load_node_edge_level_default_model(
                temp_args,
                input_dim=self.task.num_feats,
                output_dim=self.task.num_global_classes,
                v_feat_dim=self.task.data.v_dim,
                t_feat_dim=self.task.data.t_dim,
                device=self.device,
                num_nodes=self.task.num_samples,
                client_id=None,
            ).to(self.device)
            self.cluster_models.append(model)

            lr = get_param(self.args, "fedtsa_dml_lr")
            if lr is None:
                lr = self.args.lr
            self.cluster_optimizers.append(torch.optim.Adam(model.parameters(), lr=lr, weight_decay=self.args.weight_decay))

        # keep server.task.model for evaluation as the largest cluster model
        if self.cluster_models:
            self.task.load_custom_model(self.cluster_models[0])

    def _cluster_clients(self, client_times):
        num_clusters = int(get_param(self.args, "fedtsa_num_clusters"))
        prune_rates = get_param(self.args, "fedtsa_prune_rates")
        if not isinstance(prune_rates, (list, tuple)):
            prune_rates = [1.0] * num_clusters
        if len(prune_rates) != num_clusters:
            prune_rates = (list(prune_rates) + [prune_rates[-1]])[:num_clusters]

        # sort clients by runtime (ascending)
        sorted_clients = sorted(client_times.items(), key=lambda kv: kv[1])
        client_ids = [cid for cid, _ in sorted_clients]
        if num_clusters <= 1 or len(client_ids) == 0:
            return {cid: 0 for cid in client_ids}, [1.0]

        # quantile-based clustering
        splits = [math.floor(len(client_ids) * (i + 1) / num_clusters) for i in range(num_clusters - 1)]
        clusters = []
        prev = 0
        for s in splits:
            clusters.append(client_ids[prev:s])
            prev = s
        clusters.append(client_ids[prev:])

        # map cluster ids
        cluster_map = {}
        for idx, members in enumerate(clusters):
            for cid in members:
                cluster_map[cid] = idx

        # compute rates by strategy if requested
        strategy = get_param(self.args, "fedtsa_cluster_strategy")
        if strategy == "ratio" and len(sorted_clients) > 0:
            fastest = sorted_clients[0][1]
            cluster_rates = []
            for members in clusters:
                if not members:
                    cluster_rates.append(1.0)
                    continue
                mean_time = sum(client_times[c] for c in members) / len(members)
                rate = min(1.0, max(0.1, fastest / max(mean_time, 1e-6)))
                cluster_rates.append(rate)
        else:
            cluster_rates = list(prune_rates)

        return cluster_map, cluster_rates

    def _maybe_recluster(self):
        recluster_interval = int(get_param(self.args, "fedtsa_recluster_interval"))
        round_id = self.message_pool.get("round", 0)
        if self.round_last_clustered >= 0 and (round_id - self.round_last_clustered) < recluster_interval:
            return

        # use runtime proxy collected from clients
        client_times = {}
        for client_id in self.message_pool.get("sampled_clients", []):
            client_msg = self.message_pool.get(f"client_{client_id}", {})
            t = client_msg.get("train_time", None)
            if t is None:
                t = float(client_msg.get("num_samples", 1))
            client_times[client_id] = float(t)

        if not client_times:
            return

        self.cluster_map, self.cluster_rates = self._cluster_clients(client_times)
        self._build_cluster_models(self.cluster_rates)
        self.round_last_clustered = round_id

    def _aggregate_stage1(self):
        if not self.cluster_models:
            return

        # group sampled clients by cluster
        cluster_clients = {cid: [] for cid in range(len(self.cluster_models))}
        for client_id in self.message_pool.get("sampled_clients", []):
            cluster_id = self.message_pool.get(f"client_{client_id}", {}).get("cluster_id", None)
            if cluster_id is None:
                cluster_id = self.cluster_map.get(client_id, 0)
            cluster_clients.setdefault(cluster_id, []).append(client_id)

        # aggregate within each cluster
        with torch.no_grad():
            for cluster_id, clients in cluster_clients.items():
                if cluster_id >= len(self.cluster_models) or len(clients) == 0:
                    continue
                total = sum(self.message_pool[f"client_{cid}"]["num_samples"] for cid in clients)
                if total <= 0:
                    total = len(clients)

                model_state = self.cluster_models[cluster_id].state_dict()
                for name in model_state:
                    acc = None
                    for cid in clients:
                        weight = self.message_pool[f"client_{cid}"]["num_samples"] / total
                        client_state = self.message_pool[f"client_{cid}"]["weight"]
                        if name not in client_state or client_state[name].shape != model_state[name].shape:
                            continue
                        update = client_state[name].to(self.device)
                        if acc is None:
                            acc = weight * update
                        else:
                            acc = acc + weight * update
                    if acc is not None:
                        model_state[name].copy_(acc)
                self.cluster_models[cluster_id].load_state_dict(model_state)

    def _get_synthetic_batch(self):
        source = get_param(self.args, "fedtsa_synthetic_source")
        size = int(get_param(self.args, "fedtsa_synthetic_size"))

        if source == "client_data" and "client_0" in self.message_pool:
            client_id = self.message_pool["sampled_clients"][0]
            data = self.message_pool[f"client_{client_id}"].get("data_cache", None)
            if data is not None:
                return data, None

        # default: server-side data
        data = None
        mask = None
        if hasattr(self.task, "processed_data") and self.task.processed_data is not None:
            data = self.task.processed_data.get("data", None)
            mask = self.task.processed_data.get("train_mask", None)
        if data is None and hasattr(self.task, "data"):
            data = self.task.data

        if data is None:
            return None, None

        if mask is not None:
            idx = torch.where(mask)[0]
        else:
            idx = torch.arange(data.x.shape[0], device=data.x.device)

        if idx.numel() > size:
            perm = torch.randperm(idx.numel(), device=idx.device)[:size]
            idx = idx[perm]
        return data, idx

    def _stage2_dml(self):
        if not self.cluster_models:
            return

        data, idx = self._get_synthetic_batch()
        if data is None:
            return

        temperature = float(get_param(self.args, "fedtsa_temperature"))
        dml_epochs = int(get_param(self.args, "fedtsa_dml_epochs"))
        kl_weight = float(get_param(self.args, "fedtsa_kl_weight"))
        use_ce = bool(get_param(self.args, "fedtsa_use_ce"))
        ce_weight = float(get_param(self.args, "fedtsa_ce_weight"))

        for _ in range(dml_epochs):
            # compute logits for all cluster models
            logits_list = []
            for model in self.cluster_models:
                model.train()
                out = model.forward(data)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                if idx is not None:
                    logits = logits[idx]
                logits_list.append(logits)

            if not logits_list:
                return

            avg_logits = torch.stack(logits_list, dim=0).mean(dim=0)
            avg_prob = F.softmax(avg_logits / temperature, dim=1).detach()

            for model, optim, logits in zip(self.cluster_models, self.cluster_optimizers, logits_list):
                optim.zero_grad()
                log_prob = F.log_softmax(logits / temperature, dim=1)
                loss_kl = F.kl_div(log_prob, avg_prob, reduction="batchmean") * (temperature ** 2)
                loss = kl_weight * loss_kl

                if use_ce and hasattr(data, "y") and data.y is not None:
                    targets = data.y[idx] if idx is not None else data.y
                    loss_ce = F.cross_entropy(logits, targets)
                    loss = loss + ce_weight * loss_ce

                loss.backward()
                optim.step()

        # refresh server.task.model to the largest cluster model
        if self.cluster_models:
            self.task.load_custom_model(self.cluster_models[0])

    def execute(self):
        self._maybe_recluster()
        self._aggregate_stage1()
        self._stage2_dml()

    def send_message(self):
        cluster_models_state = {}
        for idx, model in enumerate(self.cluster_models):
            cluster_models_state[idx] = {k: v.detach().clone() for k, v in model.state_dict().items()}

        self.message_pool["server"] = {
            "cluster_map": self.cluster_map,
            "cluster_rates": self.cluster_rates,
            "cluster_models": cluster_models_state,
        }