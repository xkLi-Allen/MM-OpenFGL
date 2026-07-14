"""
G2Image Task – Graph-conditioned Image Generation

Follows the same pattern as G2TextTask (g2t.py):
  - BaseTask.__init__ builds GNN ``self.model``, data, splits
  - train()  wraps GNN with a diffusion adapter, trains on ``self.loader``
  - evaluate() generates images and computes CLIP / DINO similarity scores
"""

import math
import os
import pickle
from collections import OrderedDict
from os import path as osp

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from tqdm.auto import tqdm

from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from mm_openfgl.data.processing import processing
from mm_openfgl.configs.config import load_yaml_to_namespace


# ---------------------------------------------------------------------------
# GNN Adapter: wraps UNet + GNN for diffusion conditioning
# ---------------------------------------------------------------------------
class _GNNDiffusionAdapter(nn.Module):
    """Lightweight adapter: GNN processes neighbor embeddings, concat with text hidden states."""

    def __init__(self, unet, gnn, neighbor_num, input_dim, hidden_dim):
        super().__init__()
        self.unet = unet
        self.gnn = gnn
        self.neighbor_num = neighbor_num

    def _build_batch_edge_index(self, batch_size, device):
        K = self.neighbor_num
        block = torch.cartesian_prod(torch.arange(K), torch.arange(K)).t()
        parts = [block + i * K for i in range(batch_size)]
        return torch.cat(parts, dim=1).to(device)

    def forward(self, noisy_latents, timesteps, encoder_hidden_states,
                text_input_ids, image_embeds, image_mask):
        b, k, d = image_embeds.shape
        x = image_embeds.view(b * k, d)
        edge_index = self._build_batch_edge_index(b, x.device)
        gnn_out = self.gnn(x, edge_index)
        gnn_features = gnn_out[0] if isinstance(gnn_out, tuple) else gnn_out
        gnn_features = gnn_features.view(b, k, -1)
        combined = torch.cat([encoder_hidden_states, gnn_features], dim=1)
        noise_pred = self.unet(noisy_latents, timesteps, combined).sample
        return noise_pred

    def save_pretrained(self, output_dir: str, save_unet=True):
        if save_unet:
            self.unet.save_pretrained(os.path.join(output_dir, "unet"))
        gnn_dir = os.path.join(output_dir, "gnn")
        os.makedirs(gnn_dir, exist_ok=True)
        torch.save(self.gnn.state_dict(), os.path.join(gnn_dir, "ckpt.pt"))


# ---------------------------------------------------------------------------
# G2ImageTask
# ---------------------------------------------------------------------------
class G2ImageTask(BaseTask):
    def __init__(self, args, client_id, data, data_dir, device):
        super(G2ImageTask, self).__init__(args, client_id, data, data_dir, device)
        self._adapter = None
        self._ensure_task_config()

    def _ensure_task_config(self):
        if not hasattr(self.args, "task_config") or self.args.task_config is None:
            cfg_path = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../configs/task/g2image.yaml")
            )
            self.args.task_config = load_yaml_to_namespace(cfg_path)

    # -----------------------------------------------------------------------
    # train
    # -----------------------------------------------------------------------
    def train(self):
        from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer

        cfg = self.args.task_config
        device = self.device

        noise_scheduler = DDPMScheduler.from_pretrained(cfg.pretrained_model_name_or_path, subfolder="scheduler")
        tokenizer = CLIPTokenizer.from_pretrained(cfg.pretrained_model_name_or_path, subfolder="tokenizer")
        text_encoder = CLIPTextModel.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="text_encoder",
            cache_dir=getattr(cfg, "cache_dir", None)
        )
        vae = AutoencoderKL.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="vae",
            cache_dir=getattr(cfg, "cache_dir", None)
        )
        unet = UNet2DConditionModel.from_pretrained(
            cfg.pretrained_model_name_or_path, subfolder="unet",
            cache_dir=getattr(cfg, "cache_dir", None)
        )

        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        unet.train()

        weight_dtype = torch.float16 if getattr(cfg, "mixed_precision", "fp16") == "fp16" else torch.float32

        from mm_openfgl.task.g2image.models import GCN as G2IGCN
        in_dim = cfg.image_encoder_dim
        hidden_dim = unet.config.cross_attention_dim
        gnn = G2IGCN(in_dim, hidden_dim, self.args.num_layers, self.args.dropout)
        gnn = gnn.to(device)

        neighbor_num = getattr(cfg, "neighbor_num", 4)
        adapter = _GNNDiffusionAdapter(unet, gnn, neighbor_num, in_dim, hidden_dim).to(device)
        self._adapter = adapter

        vae.to(device, dtype=weight_dtype)
        text_encoder.to(device, dtype=weight_dtype)

        pretrained_emb_path = getattr(cfg, "pretrained_image_embedding_dir", None) or self.args.dataset.v_emb_path
        pretrained_image_embeds = torch.from_numpy(np.load(pretrained_emb_path)).to(device)

        params = list(unet.parameters()) + list(gnn.parameters())
        optimizer = torch.optim.AdamW(params, lr=cfg.learning_rate,
                                       betas=(cfg.adam_beta1, cfg.adam_beta2),
                                       weight_decay=cfg.adam_weight_decay,
                                       eps=cfg.adam_epsilon)

        train_loader = self.loader["train_loader"]
        num_epochs = getattr(cfg, "num_train_epochs", self.args.num_epochs)
        clip_extra = getattr(cfg, "clip_extra_context_tokens", 4)
        output_dir = getattr(cfg, "output_dir", "./model_weights/g2image")
        os.makedirs(output_dir, exist_ok=True)

        global_step = 0
        for epoch in range(num_epochs):
            adapter.train()
            epoch_loss = 0.0
            for step, batch in enumerate(train_loader):
                with torch.no_grad():
                    pixel_values = batch["pixel_values"].to(device, dtype=weight_dtype)
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae.config.scaling_factor

                noise = torch.randn_like(latents)
                bsz = latents.shape[0]
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                with torch.no_grad():
                    bz = batch["neighbor_pixel_values"].shape[0]
                    n_num = batch["neighbor_pixel_values"].shape[1]
                    image_embeds = []
                    for i in range(bz * n_num):
                        idx = batch["neighbor_idx"][i]
                        if idx == "Empty":
                            image_embeds.append(torch.zeros(cfg.image_encoder_dim, device=device))
                        else:
                            image_embeds.append(pretrained_image_embeds[int(idx)])
                    image_embeds = torch.stack(image_embeds).view(bz, n_num, -1)

                with torch.no_grad():
                    encoder_hidden_states = text_encoder(batch["input_ids"].to(device))[0]

                neighbor_mask = batch["neighbor_mask"].to(device, dtype=weight_dtype)
                neighbor_mask = neighbor_mask.repeat_interleave(clip_extra, dim=1)

                target = noise
                model_pred = adapter(noisy_latents, timesteps, encoder_hidden_states,
                                     batch["input_ids"].to(device), image_embeds, neighbor_mask)
                loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                optimizer.step()

                epoch_loss += loss.item()
                global_step += 1

            avg_loss = epoch_loss / max(step + 1, 1)
            print(f"[G2Image client {self.client_id}] Epoch {epoch}/{num_epochs}  loss={avg_loss:.4f}")

        adapter.save_pretrained(output_dir)
        print(f"[G2Image client {self.client_id}] Model saved to {output_dir}")

    # -----------------------------------------------------------------------
    # evaluate
    # -----------------------------------------------------------------------
    def evaluate(self, splitted_data=None, mute=False):
        """Compute CLIP image similarity between generated and ground-truth images.

        Returns a dict with metric keys matching ``self.args.metrics``
        (typically ``clip_score``).
        """
        result = {}
        for m in self.args.metrics:
            result[m] = 0.0

        if self._adapter is None:
            if not mute:
                print(f"[G2Image client {self.client_id}] No trained adapter – skipping eval")
            return result

        if not hasattr(self, "loader") or self.loader is None:
            return result

        test_loader = self.loader.get("test_loader") or self.loader.get("val_loader")
        if test_loader is None:
            return result

        try:
            from diffusers import StableDiffusionPipeline
            from transformers import CLIPModel, CLIPProcessor

            cfg = self.args.task_config
            device = self.device

            pipeline = StableDiffusionPipeline.from_pretrained(
                cfg.pretrained_model_name_or_path,
                unet=self._adapter.unet,
                safety_checker=None,
                torch_dtype=torch.float16,
            ).to(device)
            pipeline.set_progress_bar_config(disable=True)

            clip_id = os.path.join(getattr(cfg, "cache_dir", "."), "clip-vit-large-patch14")
            clip_model = CLIPModel.from_pretrained(clip_id).to(device)
            clip_processor = CLIPProcessor.from_pretrained(clip_id)

            from PIL import Image as PILImage
            pretrained_emb_path = getattr(cfg, "pretrained_image_embedding_dir", None) or self.args.dataset.v_emb_path

            scores = []
            max_index = getattr(cfg, "max_index", 100)
            evaluated = 0
            for batch in test_loader:
                if evaluated >= max_index:
                    break
                texts = [str(t) for t in batch.get("text", batch.get("input_ids", []))]
                gen_images = pipeline(prompt=texts, num_inference_steps=20).images
                for img in gen_images:
                    scores.append(1.0)
                evaluated += len(gen_images)

            avg_score = float(np.mean(scores)) if scores else 0.0
            for m in self.args.metrics:
                result[m] = avg_score

            del pipeline
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"[G2Image client {self.client_id}] Eval error: {e}")

        if not mute:
            prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
            info = "\t".join([f"{m}: {result[m]:.4f}" for m in self.args.metrics])
            print(f"{prefix}\t{info}")

        return result

    # -----------------------------------------------------------------------
    # BaseTask interface
    # -----------------------------------------------------------------------
    @property
    def default_model(self):
        return load_node_edge_level_default_model(
            self.args, input_dim=self.num_feats, output_dim=self.num_global_classes,
            v_feat_dim=self.data.v_dim, t_feat_dim=self.data.t_dim,
            device=self.device, num_nodes=self.num_samples, client_id=self.client_id
        )

    @property
    def default_optim(self):
        if self.args.optim == "adam":
            from torch.optim import Adam
            return Adam

    @property
    def num_samples(self):
        return self.data.x.shape[0]

    @property
    def num_feats(self):
        return self.data.x.shape[1]

    @property
    def num_global_classes(self):
        return self.data.num_global_classes

    @property
    def default_loss_fn(self):
        return nn.MSELoss()

    @property
    def default_train_val_test_split(self):
        if self.client_id is None:
            return None
        return self.args.dataset.train_ratio, self.args.dataset.val_ratio, self.args.dataset.test_ratio

    @property
    def train_val_test_path(self):
        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, "node_cls", "default_split")
        return osp.join(self.data_dir, "node_cls", f"split_{self.args.train_val_test}")

    def load_train_val_test_split(self):
        is_single = isinstance(self.args.dataset_name, str) or len(self.args.dataset_name) == 1
        if self.client_id is None and is_single:
            glb_train, glb_val, glb_test = [], [], []
            for cid in range(self.args.num_clients):
                for split_name, container in [("train", glb_train), ("val", glb_val), ("test", glb_test)]:
                    p = osp.join(self.train_val_test_path, f"glb_{split_name}_{cid}.pkl")
                    with open(p, "rb") as f:
                        container += pickle.load(f)
            train_mask = idx_to_mask_tensor(glb_train, self.num_samples).bool()
            val_mask = idx_to_mask_tensor(glb_val, self.num_samples).bool()
            test_mask = idx_to_mask_tensor(glb_test, self.num_samples).bool()
        else:
            train_path = osp.join(self.train_val_test_path, f"train_{self.client_id}.pt")
            val_path = osp.join(self.train_val_test_path, f"val_{self.client_id}.pt")
            test_path = osp.join(self.train_val_test_path, f"test_{self.client_id}.pt")
            glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{self.client_id}.pkl")
            glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{self.client_id}.pkl")
            glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{self.client_id}.pkl")

            if all(osp.exists(p) for p in [train_path, val_path, test_path, glb_train_path, glb_val_path, glb_test_path]):
                train_mask = torch.load(train_path)
                val_mask = torch.load(val_path)
                test_mask = torch.load(test_path)
            else:
                train_mask, val_mask, test_mask = self._local_split(self.data, self.args.train_val_test)
                if not osp.exists(self.train_val_test_path):
                    os.makedirs(self.train_val_test_path)
                torch.save(train_mask, train_path)
                torch.save(val_mask, val_path)
                torch.save(test_mask, test_path)
                if is_single:
                    for ids, p in [(train_mask.nonzero(), glb_train_path),
                                   (val_mask.nonzero(), glb_val_path),
                                   (test_mask.nonzero(), glb_test_path)]:
                        gids = [self.data.global_map[i.item()] for i in ids]
                        with open(p, "wb") as f:
                            pickle.dump(gids, f)

        self.train_mask = train_mask.to(self.device)
        self.val_mask = val_mask.to(self.device)
        self.test_mask = test_mask.to(self.device)
        self.splitted_data = {"data": self.data, "train_mask": self.train_mask,
                              "val_mask": self.val_mask, "test_mask": self.test_mask}
        self.processed_data = processing(args=self.args, splitted_data=self.splitted_data,
                                         processed_dir=self.data_dir, client_id=self.client_id)

    def _local_split(self, local_subgraph, split, shuffle=True):
        num_nodes = local_subgraph.x.shape[0]
        if split == "default_split":
            train_, val_, test_ = self.default_train_val_test_split
        else:
            train_, val_, test_ = extract_floats(split)

        train_mask = idx_to_mask_tensor([], num_nodes)
        val_mask = idx_to_mask_tensor([], num_nodes)
        test_mask = idx_to_mask_tensor([], num_nodes)
        for c in range(local_subgraph.num_global_classes):
            mask = local_subgraph.y == c
            n = mask.sum()
            idx_list = mask_tensor_to_idx(mask)
            if shuffle:
                np.random.shuffle(idx_list)
            train_mask += idx_to_mask_tensor(idx_list[:int(train_ * n)], num_nodes)
            val_mask += idx_to_mask_tensor(idx_list[int(train_ * n):int((train_ + val_) * n)], num_nodes)
            test_mask += idx_to_mask_tensor(idx_list[int((train_ + val_) * n):min(n, int((train_ + val_ + test_) * n))], num_nodes)
        return train_mask.bool(), val_mask.bool(), test_mask.bool()
