import torch
import torch.nn as nn
import torch.nn.functional as F

from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.calibre.calibre_config import get_param
from mm_openfgl.flcore.calibre.calibre_loss import CalibreLoss
from mm_openfgl.flcore.calibre.calibre_utils import compute_divergence_rate


class CalibreClient(BaseClient):
    """Client for Calibre-style SSL regularization with divergence-aware aggregation."""

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(CalibreClient, self).__init__(
            args, client_id, data, data_dir, message_pool, device, personalized=True
        )
        self.projector = None
        self._projector_initialized = False
        self._calibre_loss = None

    def _init_projector(self, emb_dim):
        hidden_dim = int(get_param(self.args, "calibre_proj_hidden_dim"))
        out_dim = int(get_param(self.args, "calibre_proj_out_dim"))
        self.projector = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        ).to(self.device)

        proj_lr = get_param(self.args, "calibre_proj_lr")
        if proj_lr is None:
            proj_lr = self.args.lr

        # Attach projector parameters to the task optimizer
        self.task.optim.add_param_group({"params": self.projector.parameters(), "lr": proj_lr})
        self._projector_initialized = True

    def _build_ssl_loss(self):
        self._calibre_loss = CalibreLoss(
            temperature=get_param(self.args, "calibre_temperature"),
            weight_lp=get_param(self.args, "calibre_proto_weight_lp"),
            weight_ln=get_param(self.args, "calibre_proto_weight_ln"),
            n_clusters=get_param(self.args, "calibre_proto_clusters"),
        ).to(self.device)

    def _sample_embeddings(self, embeddings, mask=None):
        if mask is not None:
            embeddings = embeddings[mask]
        max_samples = int(get_param(self.args, "calibre_max_samples"))
        if embeddings.shape[0] > max_samples:
            indices = torch.randperm(embeddings.shape[0], device=embeddings.device)[:max_samples]
            embeddings = embeddings[indices]
        return embeddings

    def _calibre_train_node_cls(self):
        data = self.task.processed_data["data"]
        train_mask = self.task.processed_data["train_mask"]

        self.task.model.train()

        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            output = self.task.model.forward(data)

            if not isinstance(output, (list, tuple)) or len(output) < 2:
                self.task.train()
                return

            logits, embeddings = output[0], output[1]
            sup_loss = self.task.loss_fn(embeddings, logits, data.y, train_mask)

            embeddings_sample = self._sample_embeddings(embeddings, train_mask)
            if embeddings_sample.shape[0] == 0:
                sup_loss.backward()
                self.task.optim.step()
                continue

            if not self._projector_initialized:
                self._init_projector(embeddings_sample.shape[1])
            if self._calibre_loss is None:
                self._build_ssl_loss()

            view_dropout = float(get_param(self.args, "calibre_view_dropout"))
            view_a = F.dropout(embeddings_sample, p=view_dropout, training=True)
            view_b = F.dropout(embeddings_sample, p=view_dropout, training=True)

            proj_a = self.projector(view_a)
            proj_b = self.projector(view_b)

            ssl_loss = self._calibre_loss((view_a, view_b), (proj_a, proj_b))
            total_loss = sup_loss + float(get_param(self.args, "calibre_ssl_weight")) * ssl_loss

            total_loss.backward()
            self.task.optim.step()

    def _compute_and_store_divergence(self):
        eval_output = self.task.evaluate(mute=True)
        embeddings = eval_output.get("embedding")
        if embeddings is None:
            self.divergence_rate = torch.tensor(1.0, device=self.device)
            return

        train_mask = getattr(self.task, "train_mask", None)
        embeddings_sample = self._sample_embeddings(embeddings, train_mask)

        n_clusters = int(get_param(self.args, "calibre_proto_clusters"))
        self.divergence_rate = compute_divergence_rate(
            embeddings_sample, n_clusters=n_clusters
        ).detach()
        if self.divergence_rate.numel() == 0:
            self.divergence_rate = torch.tensor(1.0, device=self.device)

    def execute(self):
        if "server" in self.message_pool:
            with torch.no_grad():
                for ((_, local_param), (_, global_param)) in zip(
                    self.task.model.named_parameters(),
                    self.message_pool["server"]["weight"],
                ):
                    local_param.data.copy_(global_param)

        if self.args.task == "node_cls":
            self._calibre_train_node_cls()
        else:
            self.task.train()

        self._compute_and_store_divergence()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters()),
            "divergence_rate": self.divergence_rate.detach().cpu(),
        }