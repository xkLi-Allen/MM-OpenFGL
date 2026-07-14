"""
OFA (One-For-All) Trainer — prompt-based graph foundation model.

Pretrains a backbone (e.g. MGAT) with:
  1. MoE feature alignment across heterogeneous clients
  2. Masked feature reconstruction (self-supervised)
  3. NOI (Node-of-Interest) prompt injection per task type

After pretraining the backbone + MoE are saved; downstream FL uses them
with the standard FedAvg client/server loop.
"""

import os
import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.model.moe import MoE


class DomainDecoder(nn.Module):
    def __init__(self, hid: int, out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hid, hid), nn.LayerNorm(hid), nn.GELU(),
            nn.Linear(hid, out),
        )
    def forward(self, x):
        return self.net(x)


class OFATrainer(FGLTrainer):

    def __init__(self, args):
        super().__init__(args)

        feat_dim = self.server.task.num_feats
        hid_dim = args.hid_dim

        emb_dim = hid_dim
        if hasattr(self.server.task.model, 'classifier') and hasattr(self.server.task.model.classifier, 'in_features'):
            emb_dim = self.server.task.model.classifier.in_features
        self.emb_proj = torch.nn.Linear(emb_dim, hid_dim).to(self.device) if emb_dim != hid_dim else torch.nn.Identity()

        self.moe = MoE(feat_dim, feat_dim, num_experts=2, num_selected_experts=1).to(self.device)
        self.decoder = DomainDecoder(hid_dim, feat_dim).to(self.device)
        self.mask_token = nn.Parameter(torch.randn(feat_dim, device=self.device))

        self.noi_embed = nn.Parameter(torch.randn(1, feat_dim, device=self.device) * 0.02)

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(
            args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")

        if os.path.exists(os.path.join(self.model_path, "ofa.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

        self._postprocess_features()

    def _load_pretrained_model(self, path):
        ckpt = torch.load(os.path.join(path, "ofa.pth"), map_location="cpu")
        self.server.task.model.load_state_dict(ckpt)
        moe_path = os.path.join(path, "ofa_moe.pth")
        if os.path.exists(moe_path):
            self.moe.load_state_dict(torch.load(moe_path, map_location="cpu"))

    def _postprocess_features(self):
        alpha = 0.5
        self.moe.eval()
        with torch.no_grad():
            for cid in range(self.args.num_clients):
                orig_x = self.clients[cid].task.processed_data["data"].x
                self.clients[cid].task.processed_data["data"].x = (
                    (1.0 - alpha) * orig_x + alpha * self.moe(orig_x)
                )

    def train(self):
        super().train()

    def pretrain(self):
        best_loss = float("inf")
        num_pretrain_rounds = getattr(self.args, "num_pretrain_epochs", self.args.num_rounds)

        for round_id in range(num_pretrain_rounds):
            sampled = sorted(random.sample(
                list(range(self.args.num_clients)),
                int(self.args.num_clients * self.args.client_frac)))
            print(f"[OFA pretrain] round {round_id}  clients: {sampled}")

            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled
            self.server.send_message()

            for cid in sampled:
                with torch.no_grad():
                    for (_, lp), (_, gp) in zip(
                        self.clients[cid].task.model.named_parameters(),
                        self.message_pool["server"]["weight"],
                    ):
                        lp.data.copy_(gp)

                opt = self.clients[cid].task.default_optim([
                    {"params": self.clients[cid].task.model.parameters(),
                     "lr": self.args.lr, "weight_decay": self.args.weight_decay},
                    {"params": self.moe.parameters(),
                     "lr": self.args.lr, "weight_decay": self.args.weight_decay},
                    {"params": self.decoder.parameters(),
                     "lr": self.args.lr, "weight_decay": self.args.weight_decay},
                    {"params": self.emb_proj.parameters(),
                     "lr": self.args.lr, "weight_decay": self.args.weight_decay},
                    {"params": [self.noi_embed],
                     "lr": self.args.lr, "weight_decay": 0.0},
                ])

                for _ in range(self.args.num_epochs):
                    self._train_epoch(cid, opt)

                self.clients[cid].send_message()
            self.server.execute()

            avg_loss = self._evaluate_pretrain()
            print(f"  pretrain loss: {avg_loss:.4f}  (best: {best_loss:.4f})")
            if avg_loss < best_loss:
                best_loss = avg_loss
                torch.save(self.server.task.model.state_dict(),
                           os.path.join(self.model_path, "ofa.pth"))
                torch.save(self.moe.state_dict(),
                           os.path.join(self.model_path, "ofa_moe.pth"))

    def _train_epoch(self, cid, optimizer):
        model = self.clients[cid].task.model
        model.train()
        self.moe.train()
        self.decoder.train()

        pdata = self.clients[cid].task.processed_data
        data = copy.deepcopy(pdata["data"])
        train_mask = pdata["train_mask"]

        masked_x, feat_mask = self._mask_features(data.x, train_mask)
        data.x = self.moe(masked_x)
        if not hasattr(model, 'id_embedding'):
            data = self._inject_noi(data)

        optimizer.zero_grad()
        logits, embeddings, _, _ = model(data)
        embeddings = embeddings[: pdata["data"].x.size(0)]
        embeddings = self.emb_proj(embeddings)

        recon = self.decoder(embeddings[feat_mask])
        original = pdata["data"].x[feat_mask]
        sim = F.cosine_similarity(recon, original, dim=-1)
        loss = (1.0 - sim).pow(2).mean()

        loss.backward()
        optimizer.step()

    def _inject_noi(self, data):
        """Append a virtual NOI prompt node connected to all existing nodes."""
        n = data.x.size(0)
        noi_feat = self.noi_embed.expand(1, -1)
        data.x = torch.cat([data.x, noi_feat], dim=0)

        idx = torch.arange(n, device=data.x.device)
        noi_id = torch.full_like(idx, n)
        new_edges = torch.stack([
            torch.cat([noi_id, idx]),
            torch.cat([idx, noi_id]),
        ], dim=0)
        data.edge_index = torch.cat([data.edge_index, new_edges], dim=1)
        return data

    def _mask_features(self, features, train_mask, rate=0.2):
        train_idx = torch.where(train_mask)[0]
        n_mask = int(len(train_idx) * rate)
        perm = train_idx[torch.randperm(len(train_idx))][:n_mask]

        mask = torch.zeros(features.size(0), dtype=torch.bool, device=features.device)
        mask[perm] = True

        out = features.clone()
        out[perm] = self.mask_token
        return out, mask

    def _evaluate_pretrain(self):
        total_w, total_loss = 0, 0.0
        for cid in range(self.args.num_clients):
            self.clients[cid].task.model.eval()
            self.decoder.eval()
            self.moe.eval()
            with torch.no_grad():
                pdata = self.clients[cid].task.processed_data
                data = copy.deepcopy(pdata["data"])
                masked_x, feat_mask = self._mask_features(data.x, pdata["train_mask"])
                data.x = self.moe(masked_x)
                _, emb, _, _ = self.clients[cid].task.model(data)
                emb = self.emb_proj(emb)
                recon = self.decoder(emb[feat_mask])
                original = pdata["data"].x[feat_mask]
                sim = F.cosine_similarity(recon, original, dim=-1)
                loss = (1.0 - sim).pow(2).mean().item()

            ns = self.clients[cid].task.num_samples
            total_loss += loss * ns
            total_w += ns
        return total_loss / max(total_w, 1)
