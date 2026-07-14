import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedsheafhn.fedsheafhn_config import config


class FedSheafHNClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedSheafHNClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device, personalized=True
        )

    def _load_personalized_or_global(self):
        server_msg = self.message_pool.get("server", {})
        key = f"personalized_{self.client_id}"
        src_params = server_msg.get(key, server_msg.get("weight"))
        if src_params is None:
            return
        with torch.no_grad():
            for ((_, local_param), (_, global_param)) in zip(
                self.task.model.named_parameters(), src_params
            ):
                local_param.data.copy_(global_param.data)

    def _select_pool_mask(self, pool_mode):
        if pool_mode == "train":
            return getattr(self.task, "train_mask", None)
        if pool_mode == "val":
            return getattr(self.task, "val_mask", None)
        if pool_mode == "test":
            return getattr(self.task, "test_mask", None)
        return None

    def _compute_functional_embedding(self):
        eval_out = self.task.evaluate(mute=True)
        embedding = eval_out.get("embedding")
        if embedding is None:
            return torch.zeros(self.args.hid_dim, device=self.device)
        if embedding.dim() == 1:
            embedding = embedding.unsqueeze(0)
        mask = self._select_pool_mask(config.get("embedding_pool", "train"))
        if mask is not None and mask.sum().item() > 0:
            pooled = embedding[mask].mean(dim=0)
        else:
            pooled = embedding.mean(dim=0)
        return pooled.detach().clone()

    def execute(self):
        self._load_personalized_or_global()
        self.task.train()
        functional_embedding = self._compute_functional_embedding()
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
            "functional_embedding": functional_embedding,
        }

    def send_message(self):
        return
