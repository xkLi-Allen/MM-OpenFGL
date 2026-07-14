import torch
import numpy as np
import collections
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedspa.acm import ACM
def sum_of_layer_fisher_differences(fish_dict1, fish_dict2, layer):
    total_difference = 0.0
    for key in fish_dict1:
        if layer in key:
            difference = fish_dict1[key].to(fish_dict2[key].device) - fish_dict2[key]
            total_difference += torch.sum(torch.abs(difference))
    return total_difference

def normalize_list(values):
    total = sum(values)
    if total == 0:
        return [0.0 for _ in values]
    normalized_values = [value / total for value in values]
    return normalized_values

def normalize(data):
    min_val = min(data)
    max_val = max(data)
    range_val = max_val - min_val
    if range_val == 0:
        return [0.0 for _ in data]
    normalized_data = [(x - min_val) / range_val for x in data]
    return normalized_data

class FedSPAServer(BaseServer):
    """
    FedSPAServer implements the server-side logic for the FedSPA (Federated Spectral
    and Performance-Aware) algorithm. Aggregates with Fisher-divergence-based weights
    for frequency-response layers and performance-based weights for other layers.
    """

    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):

        super(FedSPAServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self._g2text_mode = args.task in ("g2text", "g2image")
        if not self._g2text_mode:
            self.task.load_custom_model(ACM(self.task.num_feats, args.hid_dim, self.task.num_global_classes, args.num_layers, dropout=args.dropout, device=device))
   
    def execute(self):
        """
        Executes the server-side operations. This method aggregates model updates from the 
        clients by computing a weighted average of the model parameters, based on the number 
        of samples each client used for training.
        """
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])

            if self._g2text_mode:
                sampled_clients = self.message_pool["sampled_clients"]
                server_named_params = list(self.task.model.named_parameters())

                client_updates = []
                for client_id in sampled_clients:
                    client_msg = self.message_pool[f"client_{client_id}"]
                    client_weight = client_msg["num_samples"] / num_tot_samples
                    named_weight = client_msg.get("named_weight")
                    if named_weight is None:
                        named_weight = [
                            (name, local_param)
                            for (name, _), local_param in zip(server_named_params, client_msg["weight"])
                        ]
                    client_updates.append((client_weight, dict(named_weight)))

                aggregated = {}
                weight_sums = collections.defaultdict(float)

                for name, global_param in server_named_params:
                    for client_weight, local_map in client_updates:
                        local_param = local_map.get(name)
                        if local_param is None or local_param.shape != global_param.shape:
                            continue
                        local_tensor = local_param.to(global_param.device)
                        if name not in aggregated:
                            aggregated[name] = client_weight * local_tensor
                        else:
                            aggregated[name] += client_weight * local_tensor
                        weight_sums[name] += client_weight

                for name, global_param in server_named_params:
                    if name in aggregated and weight_sums[name] > 0:
                        global_param.data.copy_(aggregated[name] / weight_sums[name])
                return

            fishs = []
            radio_diffs = []
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                fishs.append(self.message_pool[f"client_{client_id}"]["fish"])
                radio_diffs.append(self.message_pool[f"client_{client_id}"]["radio_diff"])
            fish_g = self.calculate_fisher_average(fishs)
            self.weights2 = self.calculate_weights(radio_diffs)

            fisher_weights = {}
            for layer in ["fr", "be"]:
                layer_fish_diffs = []
                for fish in fishs:
                    layer_fish_diffs.append(sum_of_layer_fisher_differences(fish, fish_g, layer))
                layer_fish_diffs = normalize_list(layer_fish_diffs)
                fisher_weights[layer] = self.calculate_weights(layer_fish_diffs)

            aggregated_params = collections.defaultdict(lambda: 0)
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                for (global_name_param, local_param) in zip(self.task.model.named_parameters(), self.message_pool[f"client_{client_id}"]["weight"]):
                    if any(layer in global_name_param[0] for layer in fisher_weights.keys()):
                        for layer in fisher_weights.keys():
                            if layer in global_name_param[0]:
                                aggregated_params[global_name_param[0]] += local_param.data * fisher_weights[layer][it]
                    else:
                        aggregated_params[global_name_param[0]] += local_param.data * self.weights2[it]

            for name, param in self.task.model.named_parameters():
                if name in aggregated_params and aggregated_params[name].shape == param.data.shape:
                    param.data.copy_(aggregated_params[name])
    
    def calculate_fisher_average(self,fisher_dicts):
        if not fisher_dicts:
            raise ValueError("The list of Fisher dictionaries is empty.")
        device = self.device
        fisher_avg = {}
        for key in fisher_dicts[0].keys():
            fisher_avg[key] = torch.zeros_like(fisher_dicts[0][key], device=device)

        for fish_dict in fisher_dicts:
            for key in fish_dict:
                fisher_avg[key] += fish_dict[key].to(device)
        num_dicts = len(fisher_dicts)
        for key in fisher_avg:
            fisher_avg[key] /= num_dicts

        return fisher_avg

    def calculate_weights(self,differences):
        float_diff = [x.item() if isinstance(x, torch.Tensor) else x for x in differences]
        normalized_diff = normalize(float_diff)
        pre_weights = [np.exp(-x) for x in normalized_diff]
        sum_weights = sum(pre_weights)
        weights = [w / sum_weights for w in pre_weights]
        return weights


    def send_message(self):
        """
        Sends a message to the clients containing the updated global model parameters after 
        aggregation.
        """
        msg = {
            "weight": list(self.task.model.parameters())
        }
        if self._g2text_mode:
            msg["named_weight"] = [(name, param) for name, param in self.task.model.named_parameters()]
        self.message_pool["server"] = msg

    
