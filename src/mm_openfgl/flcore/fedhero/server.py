import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedhero._utils import resolve_config
from mm_openfgl.flcore.fedhero.client import StructureLearner


class FedHEROServer(BaseServer):
    """
    FedHEROServer aggregates the shared structure-learner parameters across clients
    and broadcasts the updated structure-learner for the next round.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedHEROServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=True)
        self.cfg = resolve_config(args)
        in_dim = getattr(args, "hid_dim", 64)
        self.global_structure_learner = StructureLearner(
            in_dim=in_dim,
            proj_dim=self.cfg["proj_dim"],
            dropout=self.cfg["dropout"],
        ).to(self.device)

    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]
        if len(sampled_clients) == 0:
            return
        total_samples = sum(self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled_clients)

        with torch.no_grad():
            for param in self.global_structure_learner.parameters():
                param.data.zero_()
            for cid in sampled_clients:
                client_weight = self.message_pool[f"client_{cid}"]["num_samples"] / total_samples
                for ((_, client_param), (_, global_param)) in zip(
                    self.message_pool[f"client_{cid}"]["structure_learner"],
                    self.global_structure_learner.named_parameters(),
                ):
                    global_param.data.add_(client_weight * client_param)

    def send_message(self):
        self.message_pool["server"] = {
            "structure_learner": list(self.global_structure_learner.named_parameters()),
        }
