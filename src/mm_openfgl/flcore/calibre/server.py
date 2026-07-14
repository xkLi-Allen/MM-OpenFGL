import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.calibre.calibre_config import get_param


class CalibreServer(BaseServer):
    """Server for Calibre: divergence-aware aggregation."""

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(CalibreServer, self).__init__(args, global_data, data_dir, message_pool, device)

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]
        if len(sampled_clients) == 0:
            return

        divergence_eps = float(get_param(self.args, "calibre_divergence_eps"))
        weight_mode = get_param(self.args, "calibre_weight_mode")

        weights = []
        for client_id in sampled_clients:
            client_msg = self.message_pool[f"client_{client_id}"]
            divergence = client_msg.get("divergence_rate", torch.tensor(1.0))
            divergence = torch.as_tensor(divergence, device=self.device)
            div_weight = 1.0 / (divergence + divergence_eps)
            if weight_mode == "samples_divergence":
                weight = div_weight * float(client_msg["num_samples"])
            else:
                weight = div_weight
            weights.append(weight)

        total_weight = torch.sum(torch.stack(weights)).item()
        if total_weight <= 0:
            total_weight = 1.0

        with torch.no_grad():
            for it, client_id in enumerate(sampled_clients):
                client_msg = self.message_pool[f"client_{client_id}"]
                weight = weights[it].item() / total_weight

                for ((_, local_param), (_, global_param)) in zip(
                    client_msg["weight"], self.task.model.named_parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def send_message(self):
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }