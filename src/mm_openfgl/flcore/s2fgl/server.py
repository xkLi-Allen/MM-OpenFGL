


import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedspa.acm import ACM


class S2fglServer(BaseServer):
    """
    S2fglServer implements the server-side logic for the S2FGL (Spectral Structural
    Federated Graph Learning) algorithm. Performs FedAvg weighted aggregation on model
    parameters and computes global prototypes via weighted averaging of client prototypes.
    """
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(S2fglServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.global_prototype = {}
        if args.task not in ("g2text", "g2image"):
            self.task.load_custom_model(
                ACM(
                    self.task.num_feats,
                    args.hid_dim,
                    self.task.num_global_classes,
                    args.num_layers,
                    dropout=args.dropout,
                    device=device,
                )
            )

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum(
                self.message_pool[f"client_{client_id}"]["num_samples"]
                for client_id in self.message_pool["sampled_clients"]
            )
            sampled = self.message_pool["sampled_clients"]
            if self.args.task not in ("g2text", "g2image"):
                for class_i in range(self.task.num_global_classes):
                    for it, client_id in enumerate(sampled):
                        weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                        if it == 0:
                            self.global_prototype[class_i] = weight * self.message_pool[f"client_{client_id}"]["local_prototype"][class_i]
                        else:
                            self.global_prototype[class_i] += weight * self.message_pool[f"client_{client_id}"]["local_prototype"][class_i]

            for it, client_id in enumerate(sampled):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                for (local_param, global_param) in zip(
                    self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def send_message(self):
        msg = {"weight": list(self.task.model.parameters())}
        if self.args.task not in ("g2text", "g2image"):
            msg["global_prototype"] = self.global_prototype
        self.message_pool["server"] = msg