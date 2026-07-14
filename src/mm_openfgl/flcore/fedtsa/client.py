import copy
import time
import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedtsa.fedtsa_config import get_param
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model


class FedTSAClient(BaseClient):
    """
    FedTSA client implementation with two-stage aggregation support.

    - Stage 1: local update on a cluster-specific model (homogeneous within cluster).
    - Stage 2: server performs DML and sends updated cluster models back.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedTSAClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.cluster_id = None
        self.cluster_rate = None
        self.runtime_ema = None

    def _build_cluster_model(self, rate):
        """Build a pruned model by scaling hidden dimension with the given rate."""
        # If task is not node/link/modal style, skip pruning to keep compatibility
        if not hasattr(self.task, "num_feats") or not hasattr(self.task, "num_global_classes"):
            return None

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
            client_id=self.client_id,
        )
        return model

    def _apply_cluster_model(self, model_state):
        """Load cluster model weights with shape-safe copy."""
        if model_state is None:
            return
        with torch.no_grad():
            state = self.task.model.state_dict()
            for name, tensor in model_state.items():
                if name in state and state[name].shape == tensor.shape:
                    state[name].copy_(tensor)
            self.task.model.load_state_dict(state)

    def _sync_cluster_info(self):
        """Update cluster assignment and model if server provides it."""
        server_msg = self.message_pool.get("server", {})
        if "cluster_map" not in server_msg:
            return

        cluster_map = server_msg["cluster_map"]
        self.cluster_id = cluster_map.get(self.client_id, self.cluster_id)

        if "cluster_rates" in server_msg and self.cluster_id is not None:
            rate = server_msg["cluster_rates"][self.cluster_id]
            if self.cluster_rate is None or abs(self.cluster_rate - rate) > 1e-6:
                model = self._build_cluster_model(rate)
                if model is not None:
                    self.task.load_custom_model(model)
                self.cluster_rate = rate

        # Load cluster model weights
        if "cluster_models" in server_msg and self.cluster_id is not None:
            cluster_models = server_msg["cluster_models"]
            if self.cluster_id in cluster_models:
                self._apply_cluster_model(cluster_models[self.cluster_id])

    def execute(self):
        self._sync_cluster_info()
        start_time = time.time()
        self.task.train()
        duration = time.time() - start_time

        if get_param(self.args, "fedtsa_use_runtime_proxy"):
            if self.runtime_ema is None:
                self.runtime_ema = duration
            else:
                alpha = get_param(self.args, "fedtsa_proxy_smoothing")
                self.runtime_ema = alpha * self.runtime_ema + (1.0 - alpha) * duration

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": {k: v.detach().clone() for k, v in self.task.model.state_dict().items()},
            "cluster_id": self.cluster_id,
            "train_time": self.runtime_ema,
        }