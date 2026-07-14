import os
import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.model.moe import MoE


class UniGraph2Server(BaseServer):
    """
    UniGraph2Server implements the server-side logic for the UniGraph2 (Universal Graph
    Model 2) algorithm. Loads and broadcasts pretrained model and MoE weights, uses MoE
    for feature alignment, and performs sample-weighted FedAvg aggregation.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(UniGraph2Server, self).__init__(args, global_data, data_dir, message_pool, device)

        num_experts = getattr(args, "unigraph2_num_experts", 2)
        num_selected_experts = getattr(args, "unigraph2_num_selected_experts", 1)
        self.moe = MoE(self.task.num_feats, self.task.num_feats, num_experts=num_experts, num_selected_experts=num_selected_experts).to(device)
        self.moe.eval()

        # Load pretrained weights if available
        self._load_pretrained_from_disk()

        # Align server-side data once for downstream evaluation
        self._features_aligned = False
        self._align_features()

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
            print(f"[UniGraph2Server] {name} load_state_dict mismatch: missing={len(missing)}, unexpected={len(unexpected)}")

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
        """按样本数加权聚合客户端模型参数。"""
        with torch.no_grad():
            sampled = self.message_pool.get("sampled_clients", [])
            if not sampled:
                return

            num_tot_samples = sum([
                self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled
            ])
            if num_tot_samples == 0:
                return

            for it, cid in enumerate(sampled):
                weight = self.message_pool[f"client_{cid}"]["num_samples"] / num_tot_samples
                client_params = self.message_pool[f"client_{cid}"]["weight"]

                for ((_, local_param), (_, global_param)) in zip(client_params, self.task.model.named_parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param

    def send_message(self):
        """广播全局模型与 MoE 权重到客户端。"""
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters()),
            "moe_state": self.moe.state_dict()
        }
