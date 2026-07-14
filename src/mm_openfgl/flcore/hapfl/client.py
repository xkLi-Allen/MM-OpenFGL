import time
import torch
import torch.nn.functional as F
from torch import nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.hapfl.hapfl_config import get_param
from mm_openfgl.flcore.hapfl._utils import (
    build_scaled_model,
    safe_load_state,
    detach_state_dict,
    compute_label_entropy,
)


class HAPFLClient(BaseClient):
    """HAPFL client with LiteModel + local model mutual learning."""

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(HAPFLClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.size_id = None
        self.lite_model = None
        self.lite_optim = None
        self.local_epochs = self.args.num_epochs
        self.assess_epochs = int(get_param(self.args, "hapfl_assess_epochs"))
        self.temperature = float(get_param(self.args, "hapfl_temperature"))
        self.lambda1 = float(get_param(self.args, "hapfl_lambda1"))
        self.lambda2 = float(get_param(self.args, "hapfl_lambda2"))
        self.lambda3 = float(get_param(self.args, "hapfl_lambda3"))
        self.lambda4 = float(get_param(self.args, "hapfl_lambda4"))

        self.entropy = compute_label_entropy(
            self.task.processed_data.get("data", None),
            self.task.processed_data.get("train_mask", None),
        )

        self.task.train = self.hapfl_train

    def _ensure_lite_model(self):
        if self.lite_model is not None:
            return
        lite_rate = float(get_param(self.args, "hapfl_lite_rate"))
        model = build_scaled_model(self.task, self.args, lite_rate, self.device, client_id=self.client_id)
        if model is None:
            model = self.task.model
        self.lite_model = model.to(self.device)
        self.lite_optim = torch.optim.Adam(self.lite_model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)

    def _maybe_switch_local_model(self, size_id, local_state):
        if size_id is None:
            return
        if self.size_id is None or self.size_id != size_id:
            rates = get_param(self.args, "hapfl_model_rates")
            rate = rates[size_id] if size_id < len(rates) else rates[-1]
            model = build_scaled_model(self.task, self.args, float(rate), self.device, client_id=self.client_id)
            if model is not None:
                self.task.load_custom_model(model)
            self.size_id = size_id
        if local_state is not None:
            safe_load_state(self.task.model, local_state)

    def _sync_from_server(self):
        server_msg = self.message_pool.get("server", {})
        size_map = server_msg.get("model_size_map", {})
        local_models = server_msg.get("local_models", {})
        epoch_map = server_msg.get("epoch_map", {})
        lite_state = server_msg.get("lite_model", None)

        size_id = size_map.get(self.client_id, None)
        local_state = local_models.get(size_id, None)

        self._ensure_lite_model()
        if lite_state is not None:
            safe_load_state(self.lite_model, lite_state)
        self._maybe_switch_local_model(size_id, local_state)
        self.local_epochs = int(epoch_map.get(self.client_id, self.args.num_epochs))

    def _forward(self, model, data):
        output = model.forward(data)
        if isinstance(output, (tuple, list)):
            logits = output[0]
            embedding = output[1] if len(output) > 1 else None
        else:
            logits = output
            embedding = None
        return logits, embedding

    def _compute_loss(self, logits, embedding, data, mask):
        try:
            return self.task.loss_fn(embedding, logits, data.y, mask)
        except Exception:
            return self.task.default_loss_fn(logits[mask], data.y[mask])

    def _assessment_train(self, data, train_mask):
        if self.lite_model is None:
            return 0.0
        self.lite_model.train()
        start = time.time()
        for _ in range(self.assess_epochs):
            self.lite_optim.zero_grad()
            logits, embedding = self._forward(self.lite_model, data)
            loss = self._compute_loss(logits, embedding, data, train_mask)
            loss.backward()
            self.lite_optim.step()
        return time.time() - start

    def hapfl_train(self, splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.processed_data
        data = splitted_data["data"]
        train_mask = splitted_data["train_mask"]

        self.task.model.train()
        self.lite_model.train()
        kl = nn.KLDivLoss(reduction="batchmean")

        for _ in range(int(self.local_epochs)):
            self.task.optim.zero_grad()
            self.lite_optim.zero_grad()

            logits_local, emb_local = self._forward(self.task.model, data)
            logits_lite, emb_lite = self._forward(self.lite_model, data)

            ce_local = self._compute_loss(logits_local, emb_local, data, train_mask)
            ce_lite = self._compute_loss(logits_lite, emb_lite, data, train_mask)

            log_p_local = F.log_softmax(logits_local[train_mask] / self.temperature, dim=1)
            p_lite = F.softmax(logits_lite[train_mask] / self.temperature, dim=1).detach()
            log_p_lite = F.log_softmax(logits_lite[train_mask] / self.temperature, dim=1)
            p_local = F.softmax(logits_local[train_mask] / self.temperature, dim=1).detach()

            kl_local = kl(log_p_local, p_lite) * (self.temperature ** 2)
            kl_lite = kl(log_p_lite, p_local) * (self.temperature ** 2)

            loss_local = self.lambda1 * ce_local + self.lambda2 * kl_local
            loss_lite = self.lambda3 * ce_lite + self.lambda4 * kl_lite
            loss = loss_local + loss_lite

            loss.backward()

            if self.task.step_preprocess is not None:
                self.task.step_preprocess()

            self.task.optim.step()
            self.lite_optim.step()

    def _compute_accuracy(self):
        try:
            result = self.task.evaluate(mute=True)
        except Exception:
            return 0.0
        for key in ["accuracy_val", "accuracy_test", "accuracy_train"]:
            if key in result:
                return float(result[key])
        return 0.0

    def execute(self):
        self._sync_from_server()
        data = self.task.processed_data["data"]
        train_mask = self.task.processed_data["train_mask"]

        assess_time = self._assessment_train(data, train_mask)

        start = time.time()
        self.task.train()
        train_time = time.time() - start

        self._last_assess_time = float(assess_time)
        self._last_train_time = float(train_time)
        self._last_accuracy = self._compute_accuracy()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": detach_state_dict(self.task.model),
            "lite_weight": detach_state_dict(self.lite_model),
            "model_size_id": self.size_id,
            "assessment_time": self._last_assess_time,
            "train_time": self._last_train_time,
            "epochs": int(self.local_epochs),
            "entropy": self.entropy,
            "accuracy": self._last_accuracy,
        }
