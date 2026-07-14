import os
import random
import torch
import torch.nn.functional as F

from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.flcore.swapgt.swapgt_config import config as swapgt_config
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients


class SwapGTTrainer(FGLTrainer):
    """SwapGT trainer with pretrain and finetune stages."""

    def __init__(self, args):
        if not hasattr(args, "model") or "swapgt" not in args.model:
            args.model = ["swapgt"]

        for key, value in swapgt_config.items():
            arg_key = f"swapgt_{key}"
            if not hasattr(args, arg_key):
                setattr(args, arg_key, value)

        super().__init__(args)

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")

        if os.path.exists(os.path.join(self.model_path, "swapgt.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

        self._apply_finetune_center_loss()

    def _apply_finetune_center_loss(self):
        flag = getattr(self.args, "swapgt_use_center_loss_finetune", True)

        def _apply(model):
            if hasattr(model, "use_center_loss"):
                model.use_center_loss = flag

        _apply(self.server.task.model)
        for client in self.clients:
            _apply(client.task.model)

    def _load_pretrained_model(self, path):
        checkpoint = torch.load(os.path.join(path, "swapgt.pth"), map_location="cpu")
        self.server.task.model.load_state_dict(checkpoint)

    def train(self):
        super().train()

    def pretrain(self):
        best_metric = float("inf")

        num_rounds = getattr(self.args, "swapgt_pretrain_rounds", None)
        if num_rounds is None:
            num_rounds = self.args.num_rounds

        num_epochs = getattr(self.args, "swapgt_pretrain_epochs", None)
        if num_epochs is None:
            num_epochs = getattr(self.args, "num_pretrain_epochs", self.args.num_epochs)

        for round_id in range(num_rounds):
            sampled_clients = sorted(
                random.sample(
                    list(range(self.args.num_clients)),
                    int(self.args.num_clients * self.args.client_frac),
                )
            )
            print(f"pretrain round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients

            self.server.send_message()

            for client_id in sampled_clients:
                self._sync_client_weights(client_id)

                optimizer = self.clients[client_id].task.default_optim(
                    self.clients[client_id].task.model.parameters(),
                    lr=self.args.swapgt_pretrain_lr,
                    weight_decay=self.args.swapgt_pretrain_weight_decay,
                )

                for _ in range(num_epochs):
                    self.train_epoch(client_id, optimizer)

                self.clients[client_id].send_message()

            self.server.execute()

            metric = self.evaluate_pretrain()
            if metric < best_metric:
                best_metric = metric
                torch.save(self.server.task.model.state_dict(), os.path.join(self.model_path, "swapgt.pth"))

        if best_metric < float("inf"):
            self._load_pretrained_model(self.model_path)

    def train_epoch(self, client_id, optimizer):
        task = self.clients[client_id].task
        data_pack = self._get_swapgt_data(task)
        data = data_pack["data"]
        mask = data_pack.get("train_mask", None)
        if mask is not None:
            mask = mask.to(data.x.device)

        model = task.model
        model.train()
        optimizer.zero_grad()

        outputs = model(data, mask=mask, return_aux=True)
        _, _, _, _, _, aux = outputs

        z_attr = aux["z_attr"]
        z_topo = aux["z_topo"]
        if mask is not None and mask.numel() == z_attr.size(0):
            z_attr = z_attr[mask]
            z_topo = z_topo[mask]

        contrastive_loss = self._contrastive_loss(z_attr, z_topo)
        center_loss = aux["center_loss_raw"]

        loss = self.args.swapgt_contrastive_weight * contrastive_loss + self.args.swapgt_center_loss_weight * center_loss
        loss.backward()
        optimizer.step()

    def evaluate_pretrain(self):
        total_samples = 0
        total_loss = 0.0

        for client_id in range(self.args.num_clients):
            task = self.clients[client_id].task
            data_pack = self._get_swapgt_data(task)
            data = data_pack["data"]
            mask = data_pack.get("val_mask", data_pack.get("train_mask", None))
            if mask is not None:
                mask = mask.to(data.x.device)

            with torch.no_grad():
                outputs = self.server.task.model(data, mask=mask, return_aux=True)
                _, _, _, _, _, aux = outputs

                z_attr = aux["z_attr"]
                z_topo = aux["z_topo"]
                if mask is not None and mask.numel() == z_attr.size(0):
                    z_attr = z_attr[mask]
                    z_topo = z_topo[mask]

                contrastive_loss = self._contrastive_loss(z_attr, z_topo)
                center_loss = aux["center_loss_raw"]
                loss = self.args.swapgt_contrastive_weight * contrastive_loss + self.args.swapgt_center_loss_weight * center_loss

            total_loss += loss.item() * task.num_samples
            total_samples += task.num_samples

        avg_loss = total_loss / max(total_samples, 1)
        print(f"Pretrain Evaluation - Loss: {avg_loss:.4f}")
        return avg_loss

    def _contrastive_loss(self, z_attr, z_topo):
        if z_attr.numel() == 0:
            return torch.tensor(0.0, device=self.device)

        z_attr = F.normalize(z_attr, dim=1)
        z_topo = F.normalize(z_topo, dim=1)
        logits = z_attr @ z_topo.t()
        logits = logits / max(self.args.swapgt_contrastive_temp, 1e-6)
        labels = torch.arange(logits.size(0), device=logits.device)

        loss_v2t = F.cross_entropy(logits, labels)
        loss_t2v = F.cross_entropy(logits.t(), labels)
        return 0.5 * (loss_v2t + loss_t2v)

    def _sync_client_weights(self, client_id):
        with torch.no_grad():
            server_msg = self.message_pool.get("server", {})
            weights = server_msg.get("weight", [])
            for ((_, local_param), (_, global_param)) in zip(
                self.clients[client_id].task.model.named_parameters(),
                weights,
            ):
                local_param.data.copy_(global_param)

    def _get_swapgt_data(self, task):
        if hasattr(task, "processed_data") and task.processed_data is not None:
            return task.processed_data
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict):
            if "forward_data" in task.splitted_data:
                data = task.splitted_data["forward_data"]
                train_mask = getattr(task, "train_mask", None)
                val_mask = getattr(task, "val_mask", None)
                if train_mask is None:
                    train_mask = torch.ones(data.num_nodes, dtype=torch.bool, device=data.x.device)
                if val_mask is None:
                    val_mask = train_mask
                return {"data": data, "train_mask": train_mask, "val_mask": val_mask}
        raise AttributeError("Task has no processed_data or forward_data for SwapGT pretrain.")
