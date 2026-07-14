import os
import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.model.moe import MoE


class UniGraph2Client(BaseClient):
    """
    UniGraph2Client implements the client-side logic for the UniGraph2 (Universal Graph
    Model 2) algorithm. Uses a Mixture-of-Experts (MoE) module for feature alignment.
    Loads pretrained weights from disk, applies MoE to align input features, and
    performs standard FedAvg training with named parameter synchronization.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(UniGraph2Client, self).__init__(args, client_id, data, data_dir, message_pool, device)

        num_experts = getattr(args, "unigraph2_num_experts", 2)
        num_selected_experts = getattr(args, "unigraph2_num_selected_experts", 1)
        self.moe = MoE(self.task.num_feats, self.task.num_feats, num_experts=num_experts, num_selected_experts=num_selected_experts).to(device)
        self.moe.eval()

        self._features_aligned = False

        # 尝试直接从磁盘加载预训练权重（若服务端未下发）
        self._load_pretrained_from_disk()

    def _model_path(self):
        dataset_name = self.args.dataset_name[0] if isinstance(self.args.dataset_name, (list, tuple)) else self.args.dataset_name
        return os.path.join(self.args.pretrain_model_path, dataset_name, f"clients_{self.args.num_clients}")

    def _load_pretrained_from_disk(self):
        model_path = self._model_path()
        model_file = os.path.join(model_path, "unigraph2.pth")
        moe_file = os.path.join(model_path, "unigraph2_moe.pth")

        if os.path.exists(model_file):
            checkpoint = torch.load(model_file, map_location="cpu")
            self._safe_load_state_dict(self.task.model, checkpoint, name="unigraph2")

        if os.path.exists(moe_file):
            checkpoint = torch.load(moe_file, map_location="cpu")
            self._safe_load_state_dict(self.moe, checkpoint, name="unigraph2_moe")
            self.moe.eval()

    def _safe_load_state_dict(self, module, state_dict, name="model"):
        missing, unexpected = module.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            print(f"[UniGraph2Client] {name} load_state_dict mismatch: missing={len(missing)}, unexpected={len(unexpected)}")

    def _align_features(self):
        if self._features_aligned:
            return

        def _align_data(data_obj):
            if data_obj is None or not hasattr(data_obj, "x"):
                return
            if getattr(data_obj, "_unigraph2_aligned", False):
                return
            if data_obj.x.device != self.device:
                data_obj.x = data_obj.x.to(self.device)
            with torch.no_grad():
                data_obj.x = self.moe(data_obj.x)
            data_obj._unigraph2_aligned = True

        for container_name in ["processed_data", "splitted_data"]:
            container = getattr(self.task, container_name, None)
            if isinstance(container, dict):
                if "data" in container:
                    _align_data(container.get("data"))
                if "forward_data" in container:
                    _align_data(container.get("forward_data"))

        self._features_aligned = True

    def execute(self):
        """同步服务端权重，执行本地训练，并应用预训练 MoE 特征对齐。"""
        server_msg = self.message_pool.get("server", {})

        # Sync model weights
        with torch.no_grad():
            weights = server_msg.get("weight", [])
            for ((_, local_param), (_, global_param)) in zip(self.task.model.named_parameters(), weights):
                local_param.data.copy_(global_param)

        # Sync MoE weights if provided by server
        moe_state = server_msg.get("moe_state", None)
        if moe_state is not None:
            self._safe_load_state_dict(self.moe, moe_state, name="unigraph2_moe")
            self.moe.eval()

        # Apply feature alignment once
        self._align_features()

        # Run task-specific training
        self.task.train()

    def send_message(self):
        """向服务端上报本地模型参数与样本数。"""
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters())
        }
