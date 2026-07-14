import math
import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.glocalfair.glocalfair_config import config
from mm_openfgl.flcore.glocalfair._utils import gini_coefficient_from_params, kmeans_1d


class GLocalFairServer(BaseServer):
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(GLocalFairServer, self).__init__(args, global_data, data_dir, message_pool, device)

    def execute(self):
        sampled = self.message_pool["sampled_clients"]
        if not sampled:
            return

        ginis = []
        for client_id in sampled:
            gini = gini_coefficient_from_params(self.message_pool[f"client_{client_id}"]["weight"])
            ginis.append(gini)

        clusters = kmeans_1d(
            ginis,
            k=config["num_clusters"],
            iters=config["kmeans_iters"],
            seed=getattr(self.args, "seed", 42),
        )

        cluster_models = []
        cluster_weights = []
        for cluster in clusters:
            cluster_clients = [sampled[idx] for idx in cluster]
            num_tot_samples = sum(
                self.message_pool[f"client_{client_id}"]["num_samples"]
                for client_id in cluster_clients
            )
            if num_tot_samples == 0:
                continue

            cluster_params = None
            for it, client_id in enumerate(cluster_clients):
                weight = (
                    self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                )
                client_params = self.message_pool[f"client_{client_id}"]["weight"]
                if it == 0:
                    cluster_params = [p[1].detach().clone() * weight for p in client_params]
                else:
                    for idx, param in enumerate(client_params):
                        cluster_params[idx] += param[1].detach() * weight

            cluster_gini = float(sum(ginis[idx] for idx in cluster) / len(cluster))
            cluster_weight = math.exp(-config["gamma"] * cluster_gini)
            cluster_models.append(cluster_params)
            cluster_weights.append(cluster_weight)

        if not cluster_models:
            return

        total_cluster_weight = sum(cluster_weights)
        if total_cluster_weight == 0:
            total_cluster_weight = 1.0

        with torch.no_grad():
            for param_idx, (_, global_param) in enumerate(self.task.model.named_parameters()):
                aggregated = None
                for cluster_idx, cluster_params in enumerate(cluster_models):
                    weight = cluster_weights[cluster_idx] / total_cluster_weight
                    if aggregated is None:
                        aggregated = cluster_params[param_idx] * weight
                    else:
                        aggregated += cluster_params[param_idx] * weight
                global_param.data.copy_(aggregated)

    def send_message(self):
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }
