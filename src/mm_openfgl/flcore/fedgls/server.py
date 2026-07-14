import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedgls.fedgls_config import config
from mm_openfgl.flcore.fedgls._utils import FeatureEncoder, get_graphless_clients


class FedGLSServer(BaseServer):
    """
    FedGLS server implementation.

    Aggregates:
    - GNN model parameters
    - feature encoder parameters
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedGLSServer, self).__init__(args, global_data, data_dir, message_pool, device, personalized=False)

        encoder_hidden_dim = config.get("encoder_hidden_dim", self.args.hid_dim)
        encoder_num_layers = config.get("encoder_num_layers", 2)
        encoder_dropout = config.get("encoder_dropout", self.args.dropout)

        self.feature_encoder = FeatureEncoder(
            input_dim=self.task.num_feats,
            hidden_dim=encoder_hidden_dim,
            output_dim=self.args.hid_dim,
            num_layers=encoder_num_layers,
            dropout=encoder_dropout,
        ).to(self.device)

        get_graphless_clients(args, message_pool, config)

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum([
                self.message_pool[f"client_{client_id}"]["num_samples"]
                for client_id in self.message_pool["sampled_clients"]
            ])

            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples

                for local_param, global_param in zip(
                    self.message_pool[f"client_{client_id}"]["gnn_weight"],
                    self.task.model.parameters(),
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

                for local_param, global_param in zip(
                    self.message_pool[f"client_{client_id}"]["encoder_weight"],
                    self.feature_encoder.parameters(),
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def send_message(self):
        self.message_pool["server"] = {
            "gnn_weight": list(self.task.model.parameters()),
            "encoder_weight": list(self.feature_encoder.parameters()),
            "graphless_clients": self.message_pool.get("fedgls_graphless_clients", []),
        }
