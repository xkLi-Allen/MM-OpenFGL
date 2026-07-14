import math
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedexp.fedexp_config import config, get_param


class FedExpServer(BaseServer):
    """
    Server for FedExP: adaptively extrapolates the global update direction.

    The implementation keeps the original idea simple:
    - Use client weight deltas to approximate a global gradient.
    - Compute an adaptive global step similar to the reference code.
    - Extrapolate with the previous estimate to accelerate convergence.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)
        self.decay = get_param(args, "fedexp_decay")
        self.epsilon = get_param(args, "fedexp_epsilon")
        self.min_global_lr = get_param(args, "fedexp_min_global_lr")
        self.max_global_lr = get_param(args, "fedexp_max_global_lr")
        self.local_lr_proxy = get_param(args, "fedexp_local_lr")
        if self.local_lr_proxy is None:
            self.local_lr_proxy = getattr(args, "lr", config.get("fedexp_local_lr"))
        # Store previous estimate for extrapolation
        self.prev_estimate = parameters_to_vector(self.task.model.parameters()).detach().clone()

    def _flatten_named_params(self, named_params):
        params_only = [param for _, param in named_params]
        return parameters_to_vector(params_only)

    def execute(self):
        sampled_clients = self.message_pool.get("sampled_clients", [])
        if not sampled_clients:
            return

        total_samples = sum(self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled_clients)
        if total_samples == 0:
            return

        current_vec = parameters_to_vector(self.task.model.parameters()).detach().clone()
        grad_estimate = torch.zeros_like(current_vec)
        grad_norm_acc = torch.tensor(0.0, device=current_vec.device)
        weight_sum = 0.0

        for cid in sampled_clients:
            client_msg = self.message_pool[f"client_{cid}"]
            client_weight = client_msg["num_samples"] / total_samples
            client_vec = self._flatten_named_params(client_msg["weight"]).detach().clone()
            # Approximate gradient: w_local = w_global - lr * grad  => grad ≈ (w_global - w_local)/lr
            update_dir = (current_vec - client_vec) / max(self.local_lr_proxy, 1e-12)
            grad_estimate += client_weight * update_dir
            grad_norm_acc += client_weight * torch.norm(update_dir) ** 2
            weight_sum += client_weight

        if weight_sum > 0:
            grad_estimate = grad_estimate / weight_sum
            grad_norm_mean = grad_norm_acc / weight_sum
        else:
            grad_norm_mean = torch.tensor(0.0, device=current_vec.device)

        denom = torch.norm(grad_estimate) ** 2 + len(sampled_clients) * self.epsilon
        if denom == 0:
            eta_g = self.min_global_lr
        else:
            eta_g = float(0.5 * grad_norm_mean / denom)
            eta_g = max(self.min_global_lr, eta_g)
            if not math.isinf(self.max_global_lr):
                eta_g = min(self.max_global_lr, eta_g)

        eta_g_tensor = torch.tensor(eta_g, device=current_vec.device, dtype=current_vec.dtype)
        new_estimate = current_vec - eta_g_tensor * grad_estimate

        # Extrapolate using previous estimate (Polyak-style averaging)
        if self.prev_estimate is not None:
            extrapolated = 0.5 * (new_estimate + self.prev_estimate)
        else:
            extrapolated = new_estimate

        vector_to_parameters(extrapolated, self.task.model.parameters())
        self.prev_estimate = new_estimate.detach().clone()

        self.message_pool["fedexp_eta_g"] = eta_g
        # Light decay on epsilon for stability, mirroring reference implementation
        self.epsilon *= self.decay ** 2

    def send_message(self):
        # Broadcast the current global model
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters())
        }
