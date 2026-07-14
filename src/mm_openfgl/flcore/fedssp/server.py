import torch
from mm_openfgl.flcore.base import BaseServer


class FedSSPServer(BaseServer):
    """
    Server side for FedSSP within the MM_OpenFGL framework.

    Responsibilities:
    - Aggregate client weights with sample-size weighting (FedAvg style).
    - Aggregate client embedding means into a global consensus vector.
    - Broadcast updated weights and consensus to clients via ``message_pool``.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)

    def execute(self):
        # aggregate model parameters and embedding means
        sampled_clients = self.message_pool["sampled_clients"]
        num_tot_samples = sum([
            self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled_clients
        ])

        consensus_accumulator = None

        with torch.no_grad():
            for it, cid in enumerate(sampled_clients):
                weight = self.message_pool[f"client_{cid}"]["num_samples"] / num_tot_samples
                client_payload = self.message_pool[f"client_{cid}"]

                # aggregate model params
                for ((_, local_param), (_, global_param)) in zip(
                    client_payload["weight"], self.task.model.named_parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

                # aggregate consensus vector if provided
                if "consensus" in client_payload:
                    client_consensus = client_payload["consensus"].to(self.device)
                    if consensus_accumulator is None:
                        consensus_accumulator = weight * client_consensus
                    else:
                        consensus_accumulator += weight * client_consensus

        # store aggregated consensus for broadcasting
        self.global_consensus = consensus_accumulator

    def send_message(self):
        payload = {
            "weight": list(self.task.model.named_parameters())
        }
        if hasattr(self, "global_consensus") and self.global_consensus is not None:
            payload["consensus"] = self.global_consensus
        self.message_pool["server"] = payload


