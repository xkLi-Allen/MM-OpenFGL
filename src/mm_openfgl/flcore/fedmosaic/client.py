import copy
import torch
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedmosaic.fedmosaic_config import config
from mm_openfgl.flcore.fedmosaic._utils import sanitize_gradient, pad_or_project, copy_named_params
from mm_openfgl.flcore.fedmosaic.adapter import FedMosaicModelWrapper


class FedMosaicClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedMosaicClient, self).__init__(args, client_id, data, data_dir, message_pool, device, personalized=True)
        self.ema_grad = None
        self.frozen_model = None
        self._setup_adapter()
        self._setup_frozen_model()

    def _setup_adapter(self):
        if not config["enable_adapter"]:
            self.adapter_enabled = False
            return
        self.adapter_enabled = True
        num_classes = getattr(self.task, "num_global_classes", None)
        if num_classes is None:
            self.adapter_enabled = False
            return
        wrapper = FedMosaicModelWrapper(
            self.task.model,
            num_classes=num_classes,
            rank=config["adapter_rank"],
            beta_init=config["adapter_beta_init"],
            seed=config["adapter_seed"],
        )
        self.task.load_custom_model(wrapper)

    def _setup_frozen_model(self):
        if config["enable_adapter"] and hasattr(self.task.model, "base_model"):
            base_model = self.task.model.base_model
        else:
            base_model = self.task.model
        self.frozen_model = copy.deepcopy(base_model).to(self.device)
        self.frozen_model.eval()

    def execute(self):
        self._sync_from_server()
        self.task.train()
        self._update_relevance_gradient()

    def _sync_from_server(self):
        server_payload = self.message_pool.get("server", {})
        if f"personalized_{self.client_id}" in server_payload:
            params = server_payload[f"personalized_{self.client_id}"]
            self._load_base_params(params)
        elif "weight" in server_payload:
            self._load_base_params(server_payload["weight"])

        if self.adapter_enabled:
            if f"personalized_adapter_{self.client_id}" in server_payload:
                self._load_global_adapter(server_payload[f"personalized_adapter_{self.client_id}"])
            elif "global_adapter" in server_payload:
                self._load_global_adapter(server_payload["global_adapter"])

    def _load_base_params(self, params):
        if hasattr(self.task.model, "base_model"):
            copy_named_params(self.task.model.base_model.named_parameters(), params)
        else:
            copy_named_params(self.task.model.named_parameters(), params)

    def _load_global_adapter(self, params):
        if hasattr(self.task.model, "global_adapter"):
            copy_named_params(self.task.model.global_adapter.named_parameters(), params)

    def _select_train_indices(self, data, train_mask):
        if train_mask is None:
            return None
        idx = train_mask.nonzero(as_tuple=False).view(-1)
        if idx.numel() == 0:
            return None
        if config["grad_batch_size"] <= 0 or idx.numel() <= config["grad_batch_size"]:
            return idx
        perm = torch.randperm(idx.numel(), device=idx.device)
        return idx[perm[: config["grad_batch_size"]]]

    def _update_relevance_gradient(self):
        round_id = self.message_pool.get("round", 0)
        if config["grad_interval"] > 1 and round_id % config["grad_interval"] != 0:
            return
        data = getattr(self.task, "processed_data", None)
        if data is None:
            data = getattr(self.task, "splitted_data", None)
        if not data or "data" not in data or "train_mask" not in data:
            return
        train_data = data["data"]
        train_mask = data["train_mask"]
        idx = self._select_train_indices(train_data, train_mask)
        if idx is None:
            return
        outputs = self.frozen_model(train_data)
        logits = outputs[0] if isinstance(outputs, (list, tuple)) else outputs
        labels = train_data.y
        loss = F.cross_entropy(logits[idx], labels[idx])
        classifier = getattr(self.frozen_model, "classifier", None)
        if classifier is None:
            return
        grads = torch.autograd.grad(loss, list(classifier.parameters()), retain_graph=False, create_graph=False)
        grad_vec = torch.cat([g.reshape(-1) for g in grads if g is not None], dim=0)
        if self.ema_grad is None:
            self.ema_grad = grad_vec.detach()
        else:
            self.ema_grad = (1.0 - config["ema_alpha"]) * self.ema_grad + config["ema_alpha"] * grad_vec.detach()
        sanitized = sanitize_gradient(self.ema_grad, config["noise_scale"], config["grad_subsample_ratio"])
        sanitized = pad_or_project(sanitized, config["grad_projection_dim"], config["grad_projection_seed"])
        self.message_pool[f"client_{self.client_id}"] = self.message_pool.get(f"client_{self.client_id}", {})
        self.message_pool[f"client_{self.client_id}"]["grad_vec"] = sanitized

    def send_message(self):
        payload = {
            "num_samples": self.task.num_samples,
            "weight": list(self._base_named_params()),
        }
        if self.adapter_enabled and hasattr(self.task.model, "local_adapter"):
            payload["local_adapter"] = list(self.task.model.local_adapter.named_parameters())
        if f"client_{self.client_id}" in self.message_pool and "grad_vec" in self.message_pool[f"client_{self.client_id}"]:
            payload["grad_vec"] = self.message_pool[f"client_{self.client_id}"]["grad_vec"]
        self.message_pool[f"client_{self.client_id}"] = payload

    def _base_named_params(self):
        if hasattr(self.task.model, "base_model"):
            return self.task.model.base_model.named_parameters()
        return self.task.model.named_parameters()
