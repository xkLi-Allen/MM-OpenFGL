import torch
import torch.nn as nn
import torch.nn.functional as F

from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.utils.metrics import compute_supervised_metrics

from .fed_iih_disen import DisentangledGNN
from .fed_iih_hvae import HVAE


class FedIIHClient(BaseClient):
    """
    FedIIH client:
    - global parameter synchronization
    - combined optimization: GNN (classification) + HVAE (latent disentanglement)
    """

    MULTI_LABEL_DATASETS = ["Minesweeper", "Tolokers", "Questions"]

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super().__init__(args, client_id, data, data_dir, message_pool, device, personalized=True)

        self._g2text_mode = args.task in ("g2text", "g2image")

        if not self._g2text_mode:
            self.task.load_custom_model(
                DisentangledGNN(
                    nfeat=self.task.num_feats,
                    nclass=self.task.num_global_classes,
                    args=args,
                )
            )

            self.hvae = HVAE(args.hid_dim, self.task.num_feats, args).to(device)
            base_lr = getattr(args, "base_lr", 0.05)
            weight_decay = getattr(args, "weight_decay", 5e-4)
            self.optimizer_vae = torch.optim.Adam(self.hvae.parameters(), lr=base_lr, weight_decay=weight_decay)

            if args.dataset in self.MULTI_LABEL_DATASETS:
                self.ce_loss = nn.BCEWithLogitsLoss()
            else:
                self.ce_loss = nn.CrossEntropyLoss()

            self._base_task_evaluate = self.task.evaluate
            self.task.evaluate = self.evaluate

            if args.task in ("modal_match", "modal_retrieval"):
                self.task._forward = self._disen_forward
            elif args.task == "modal_align":
                self.task._forward = self._align_forward

        self.Alpha_mu = None
        self.Beta_mu = None

    def _disen_forward(self, data=None):
        if data is None:
            data = self.task.processed_data["data"]
        z_mu_n, _, z_mu_e, _ = self.task.model.encode_for_HVAE(data)
        logits = self.task.model(data)
        embedding = torch.cat([z_mu_n, z_mu_e], dim=1)
        return logits, embedding, z_mu_n, z_mu_e

    def _align_forward(self, data=None):
        """Forward for modal_align with DisentangledGNN.

        DisentangledGNN decomposes by structural factors (node/edge), not by
        modality, so z_mu_n ≈ z_mu_e and cosine similarity ≈ 1.0.
        Instead, feed each modality separately through PCA (zeroing the other)
        to get modality-specific representations with proper gradient flow.
        """
        if data is None:
            data = self.task.processed_data["data"]
        z_mu_n, _, z_mu_e, _ = self.task.model.encode_for_HVAE(data)
        logits = self.task.model(data)
        embedding = torch.cat([z_mu_n, z_mu_e], dim=1)

        v_dim = getattr(data, "v_dim", 0)
        t_dim = getattr(data, "t_dim", 0)
        if v_dim > 0 and t_dim > 0:
            feat = data.x
            N = feat.shape[0]
            dev = feat.device
            v_input = torch.cat([feat[:, :v_dim], torch.zeros(N, t_dim, device=dev)], dim=1)
            t_input = torch.cat([torch.zeros(N, v_dim, device=dev), feat[:, v_dim:]], dim=1)
            v_rep = F.leaky_relu(self.task.model.pca(v_input))
            t_rep = F.leaky_relu(self.task.model.pca(t_input))
        else:
            v_rep = z_mu_n
            t_rep = z_mu_e

        return logits, embedding, v_rep, t_rep

    # ------------------------------------------------------------------
    # Trainer calls client.execute()
    # ------------------------------------------------------------------
    def execute(self):
        if self._g2text_mode:
            with torch.no_grad():
                server_w = self.message_pool.get("server", {}).get("weight")
                if server_w is not None:
                    for p_local, p_global in zip(self.task.model.parameters(), server_w):
                        if p_local.shape == p_global.shape:
                            p_local.data.copy_(p_global.to(self.device))
            self.task.train()
            return

        global_msg = self.message_pool.get("server", {})

        global_weights = global_msg.get("weight")
        if global_weights is None:
            raise RuntimeError("Server did not send global weights.")

        personalized_weights = global_msg.get(f"personalized_{self.client_id}")
        weights_to_load = personalized_weights if personalized_weights is not None else global_weights

        with torch.no_grad():
            for p_local, p_global in zip(self.task.model.parameters(), weights_to_load):
                p_local.data.copy_(p_global.to(self.device))

        if "Alpha_mu" in global_msg:
            self.Alpha_mu = torch.tensor(global_msg["Alpha_mu"], device=self.device)
        if "Beta_mu" in global_msg:
            self.Beta_mu = torch.tensor(global_msg["Beta_mu"], device=self.device)

        self.train()

    # ------------------------------------------------------------------
    def train(self):
        data = self.task.processed_data["data"].to(self.device)
        train_mask = self.task.processed_data["train_mask"].to(self.device)

        # ========= train GNN =========
        self.task.model.train()

        if self.args.task in ("modal_match", "modal_retrieval", "modal_align"):
            self.task.train()
        else:
            for _ in range(self.args.num_epochs):
                self.task.optim.zero_grad()
                logits = self.task.model(data)

                if self.args.dataset in self.MULTI_LABEL_DATASETS:
                    loss = self.ce_loss(logits[train_mask].view(-1), data.y[train_mask].view(-1).float())
                else:
                    loss = self.ce_loss(logits[train_mask], data.y[train_mask])

                loss.backward()
                self.task.optim.step()

        # ========= train HVAE =========
        self.hvae.train()
        if self.Alpha_mu is None:
            self.Alpha_mu = torch.zeros(self.hvae.latent_factor_dims, device=self.device)
        if self.Beta_mu is None:
            self.Beta_mu = torch.zeros(self.hvae.latent_factor_dims, device=self.device)
        
        edge_index = data.edge_index.to(self.device)
        num_nodes = getattr(data, "num_nodes", data.x.size(0))
        adj = torch.zeros((num_nodes, num_nodes), device=self.device)
        adj[edge_index[0], edge_index[1]] = 1
        # make symmetric if graph is undirected
        adj = (adj + adj.t() > 0).float()
        for _ in range(self.args.num_epochs):
            self.optimizer_vae.zero_grad()

            mu_n, logvar_n, mu_e, logvar_e = self.task.model.encode_for_HVAE(data)
            z_n, z_e = self.hvae.sampling(mu_n, logvar_n, mu_e, logvar_e)
            edge_logits = self.hvae.decode(z_n, z_e)

            loss_vae = self.hvae.loss_function(
                data, mu_n, logvar_n, mu_e, logvar_e, self.Alpha_mu, self.Beta_mu, edge_logits,adj
            )
            loss_vae.backward()
            self.optimizer_vae.step()

        self.z_mu_n = mu_n.detach()
        self.z_logvar_n = logvar_n.detach()
        self.z_mu_e = mu_e.detach()
        self.z_logvar_e = logvar_e.detach()

    # ------------------------------------------------------------------
    def evaluate(self, splitted_data=None, mute=False):
        if splitted_data is None:
            splitted_data = self.task.splitted_data

        if self.args.task == "modal_align":
            return self._base_task_evaluate(splitted_data, mute)

        if self.args.task == "modal_match":
            data = splitted_data["data"].to(self.device)
            train_mask = splitted_data["train_mask"].to(self.device)
            val_mask = splitted_data["val_mask"].to(self.device)
            test_mask = splitted_data["test_mask"].to(self.device)

            self.task.model.eval()
            with torch.no_grad():
                if hasattr(self.task.model, "encode_for_HVAE"):
                    z_mu_n, _, z_mu_e, _ = self.task.model.encode_for_HVAE(data)
                    v_emb = z_mu_n
                    t_emb = z_mu_e
                    embedding = torch.cat([z_mu_n, z_mu_e], dim=1)
                    logits = self.task.model(data)
                else:
                    output = self.task.model(data)
                    if isinstance(output, (list, tuple)) and len(output) >= 4:
                        logits, embedding, v_emb, t_emb = output[:4]
                    else:
                        logits = output
                        embedding = output
                        v_emb = output
                        t_emb = output

                loss_train, logits_train, labels_train = self.task.loss_fn(v_emb, t_emb, train_mask, deterministic_neg=True)
                loss_val, logits_val, labels_val = self.task.loss_fn(v_emb, t_emb, val_mask, deterministic_neg=True)
                loss_test, logits_test, labels_test = self.task.loss_fn(v_emb, t_emb, test_mask, deterministic_neg=True)

                eval_output = {
                    "embedding": embedding,
                    "logits": logits,
                    "loss_train": loss_train,
                    "loss_val": loss_val,
                    "loss_test": loss_test,
                }

                metrics_train = compute_supervised_metrics(self.args.metrics, logits_train, labels_train, "train")
                metrics_val = compute_supervised_metrics(self.args.metrics, logits_val, labels_val, "val")
                metrics_test = compute_supervised_metrics(self.args.metrics, logits_test, labels_test, "test")
                eval_output.update(metrics_train)
                eval_output.update(metrics_val)
                eval_output.update(metrics_test)

            if not mute:
                info = ""
                for key, val in eval_output.items():
                    try:
                        info += f"\t{key}: {val:.4f}"
                    except Exception:
                        continue
                prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
                print(prefix + info)
            return eval_output

        if self.args.task == "modal_retrieval":
            data = splitted_data["data"].to(self.device)
            train_mask = splitted_data["train_mask"].to(self.device)
            val_mask = splitted_data["val_mask"].to(self.device)
            test_mask = splitted_data["test_mask"].to(self.device)

            self.task.model.eval()
            if hasattr(self.task, "retrieval_model"):
                self.task.retrieval_model.eval()

            with torch.no_grad():
                if hasattr(self.task.model, "encode_for_HVAE"):
                    z_mu_n, _, z_mu_e, _ = self.task.model.encode_for_HVAE(data)
                    v_emb = z_mu_n
                    t_emb = z_mu_e
                    embedding = torch.cat([z_mu_n, z_mu_e], dim=1)
                    logits = self.task.model(data)
                else:
                    output = self.task.model(data)
                    if isinstance(output, (list, tuple)) and len(output) >= 4:
                        logits, embedding, v_emb, t_emb = output[:4]
                    else:
                        logits = output
                        embedding = output
                        v_emb = output
                        t_emb = output

                if hasattr(self.task, "retrieval_model"):
                    proj_t_emb, proj_v_emb = self.task.retrieval_model(v_emb, t_emb)
                else:
                    proj_v_emb, proj_t_emb = v_emb, t_emb

                loss_train = self.task.info_nce_loss(proj_v_emb, proj_t_emb, train_mask, no_grad=True)
                loss_val = self.task.info_nce_loss(proj_v_emb, proj_t_emb, val_mask, no_grad=True)
                loss_test = self.task.info_nce_loss(proj_v_emb, proj_t_emb, test_mask, no_grad=True)

                eval_output = {
                    "embedding": embedding,
                    "logits": logits,
                    "loss_train": loss_train,
                    "loss_val": loss_val,
                    "loss_test": loss_test,
                }

                if hasattr(self.task, "retrieval_model"):
                    proj_t_eval, proj_v_eval = self.task.retrieval_model(v_emb, t_emb)
                else:
                    proj_v_eval, proj_t_eval = v_emb, t_emb
                metrics_train = self.task.retrieval_metrics(proj_v_eval, proj_t_eval, train_mask, suffix="train")
                metrics_val = self.task.retrieval_metrics(proj_v_eval, proj_t_eval, val_mask, suffix="val")
                metrics_test = self.task.retrieval_metrics(proj_v_eval, proj_t_eval, test_mask, suffix="test")
                eval_output.update(metrics_train)
                eval_output.update(metrics_val)
                eval_output.update(metrics_test)

                if hasattr(self.task, "_alias_metrics"):
                    eval_output.update(self.task._alias_metrics(metrics_train, "train"))
                    eval_output.update(self.task._alias_metrics(metrics_val, "val"))
                    eval_output.update(self.task._alias_metrics(metrics_test, "test"))

            if not mute:
                info = ""
                for key, val in eval_output.items():
                    try:
                        info += f"\t{key}: {val:.4f}"
                    except Exception:
                        continue
                prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
                print(prefix + info)
            return eval_output
        data = splitted_data["data"].to(self.device)
        train_mask = splitted_data["train_mask"].to(self.device)
        val_mask = splitted_data["val_mask"].to(self.device)
        test_mask = splitted_data["test_mask"].to(self.device)

        self.task.model.eval()
        with torch.no_grad():
            logits = self.task.model(data)

            if self.args.dataset in self.MULTI_LABEL_DATASETS:
                loss_train = self.ce_loss(logits[train_mask].view(-1), data.y[train_mask].view(-1).float())
                loss_val = self.ce_loss(logits[val_mask].view(-1), data.y[val_mask].view(-1).float())
                loss_test = self.ce_loss(logits[test_mask].view(-1), data.y[test_mask].view(-1).float())
            else:
                loss_train = self.ce_loss(logits[train_mask], data.y[train_mask])
                loss_val = self.ce_loss(logits[val_mask], data.y[val_mask])
                loss_test = self.ce_loss(logits[test_mask], data.y[test_mask])

        metrics_train = compute_supervised_metrics(self.args.metrics, logits[train_mask], data.y[train_mask], "train")
        metrics_val = compute_supervised_metrics(self.args.metrics, logits[val_mask], data.y[val_mask], "val")
        metrics_test = compute_supervised_metrics(self.args.metrics, logits[test_mask], data.y[test_mask], "test")

        result = {
            "logits": logits,
            "loss_train": loss_train,
            "loss_val": loss_val,
            "loss_test": loss_test,
            **metrics_train,
            **metrics_val,
            **metrics_test,
        }
        return result

    # ------------------------------------------------------------------
    def send_message(self):
        import numpy as np
        msg = {
            "num_samples": self.task.num_samples,
            "weight": [p.detach().cpu() for p in self.task.model.parameters()],
        }
        if self._g2text_mode:
            dim = self.args.hid_dim
            msg.update({
                "z_mu_n": np.zeros(dim),
                "z_logvar_n": np.zeros(dim),
                "z_mu_e": np.zeros(dim),
                "z_logvar_e": np.zeros(dim),
            })
        else:
            msg.update({
                "z_mu_n": self.z_mu_n.mean(dim=0).cpu().numpy(),
                "z_logvar_n": self.z_logvar_n.mean(dim=0).cpu().numpy(),
                "z_mu_e": self.z_mu_e.mean(dim=0).cpu().numpy(),
                "z_logvar_e": self.z_logvar_e.mean(dim=0).cpu().numpy(),
            })
        self.message_pool[f"client_{self.client_id}"] = msg
