import torch
import numpy as np

from mm_openfgl.flcore.base import BaseServer


class MhPFLIDServer(BaseServer):
    """
    Minimal server for MH-pFlid adaptation using our framework.
    Aggregates compressed student updates (same IO contract as FedKD) and
    broadcasts aggregated parameters to clients.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(MhPFLIDServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.aggregated_para = None

    def execute(self):
        with torch.no_grad():
            assert "sampled_clients" in self.message_pool and len(self.message_pool["sampled_clients"]) > 0
            # Collect intersection of parameter names across sampled clients (shared params only)
            param_names = None
            for client_id in self.message_pool["sampled_clients"]:
                names = set(self.message_pool[f"client_{client_id}"].get("compressed_update", {}).keys())
                param_names = names if param_names is None else param_names & names
            param_names = param_names or set()

            aggregated = {}
            for name in param_names:
                recon_list = []
                shapes = []
                for client_id in self.message_pool["sampled_clients"]:
                    update_dict = self.message_pool[f"client_{client_id}"].get("compressed_update", {})
                    compressed_update = update_dict.get(name)
                    if compressed_update is None:
                        recon_list = []
                        break
                    if isinstance(compressed_update, list) and len(compressed_update) == 3:
                        u, sigma, v = compressed_update
                        recon = u * sigma @ v
                    else:
                        recon = compressed_update
                    recon_arr = np.array(recon)
                    shapes.append(recon_arr.shape)
                    recon_list.append(recon_arr)
                if len(recon_list) == 0:
                    continue
                if len(set(shapes)) > 1:
                    # shape mismatch: skip to keep only truly shared structure
                    continue
                aggregated[name] = np.mean(recon_list, axis=0)

            self.aggregated_para = aggregated

    def send_message(self):
        self.message_pool["server"] = {
            "aggregated_para": self.aggregated_para
        }
