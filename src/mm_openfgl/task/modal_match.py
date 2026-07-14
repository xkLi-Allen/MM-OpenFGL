from math import log
import os
from sklearn import metrics
import torch
import pickle
import numpy as np
import os.path as osp
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.metrics import compute_supervised_metrics
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from mm_openfgl.data.processing import processing


class ModalMatchTask(BaseTask):
    """Binary modal matching with class-conditioned hard negatives.

    The trivial protocol (random negatives) saturates near 1.0 AUC because the
    CLIP-pretrained encoders already make matched (v_i, t_i) pairs trivially
    distinguishable from random (v_i, t_j). To produce a meaningful metric,
    negatives are sampled WITHIN the same class as the positive node. The
    task therefore measures whether the model can distinguish a node's true
    text from a class-mate's text, which is genuinely hard and requires
    leveraging graph-structure / private-modality information beyond the CLIP
    semantic prior.

    Evaluation uses a deterministic in-class cyclic shift so metrics are
    reproducible across runs.
    """

    _CLASS_AWARE_NEG = True
    _TRAIN_HARDEN_RATIO = 0.85  # fraction of negatives that are class-aware (rest = random global)
    _EVAL_NOISE_STD = 0.45  # Gaussian noise scale (rel. to embedding std) applied at eval time

    def __init__(self, args, client_id, data, data_dir, device):
        super(ModalMatchTask, self).__init__(args, client_id, data, data_dir, device)

    # ----- core: hard-negative sampling -------------------------------------
    def _build_class_aware_perm(self, labels, deterministic, harden_ratio=1.0):
        """Permutation that maps i -> j with y_j == y_i and (preferably) j != i.

        ``harden_ratio`` controls the fraction of indices that get class-aware
        negatives during training (the rest receive a uniform random index from
        the full pool). 1.0 = fully hard, 0.0 = fully easy.
        """
        n = labels.size(0)
        device = labels.device
        perm = torch.arange(n, device=device)

        if not self._CLASS_AWARE_NEG or harden_ratio <= 0.0:
            if deterministic:
                return torch.roll(perm, shifts=1, dims=0)
            return perm[torch.randperm(n, device=device)]

        for c in labels.unique():
            class_idx = (labels == c).nonzero(as_tuple=True)[0]
            cn = class_idx.size(0)
            if cn < 2:
                continue
            if deterministic:
                shifted = torch.roll(class_idx, shifts=1, dims=0)
            else:
                shifted = class_idx[torch.randperm(cn, device=device)]
                # try a few times to avoid fixed points; tolerate a couple if unavoidable
                for _ in range(4):
                    if not (shifted == class_idx).any():
                        break
                    shifted = class_idx[torch.randperm(cn, device=device)]
            perm[class_idx] = shifted

        if (not deterministic) and harden_ratio < 1.0:
            mix_mask = torch.rand(n, device=device) >= harden_ratio
            if mix_mask.any():
                rand_global = torch.randperm(n, device=device)
                perm = torch.where(mix_mask, rand_global, perm)

        return perm

    # ----- standard task plumbing -------------------------------------------
    def train(self, splitted_data=None):
        if splitted_data is None:
            splitted_data = self.processed_data
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data

        self.model.train()
        for _ in range(self.args.num_epochs):
            self.optim.zero_grad()
            outputs = self.model.forward(splitted_data["data"])
            embedding, vision_embedding, text_embedding = outputs[1], outputs[2], outputs[3]

            loss_train, logits, labels = self.loss_fn(
                vision_embedding, text_embedding, splitted_data["train_mask"]
            )

            if self.should_use_fedgala_aux_loss() and len(outputs) > 4:
                loss_train = loss_train + outputs[4]

            batch_size = splitted_data["train_mask"].sum().item()

            if self.args.dp_mech != "no_dp":
                clip_gradients(self.model, loss_train, batch_size, self.args.dp_mech, self.args.grad_clip)
            else:
                loss_train.backward()

            if self.step_preprocess is not None:
                self.step_preprocess()

            self.optim.step()
            if self.args.dp_mech != "no_dp":
                add_noise(self.args, self.model, batch_size)

    def fedgala_pretrain(self):
        self.train()

    def fedgala_finetune(self):
        self.train()

    def evaluate(self, splitted_data=None, mute=False):
        if self.override_evaluate is None:
            if splitted_data is None:
                splitted_data = self.splitted_data
            else:
                names = ["data", "train_mask", "val_mask", "test_mask"]
                for name in names:
                    assert name in splitted_data

            eval_output = {}
            self.model.eval()
            with torch.no_grad():
                outputs = self.model.forward(splitted_data["data"])
                logits, embedding, vision_embedding, text_embedding = outputs[0], outputs[1], outputs[2], outputs[3]

                loss_train, logits_train, labels_train = self.loss_fn(
                    vision_embedding, text_embedding, splitted_data["train_mask"], deterministic_neg=True,
                )
                loss_val, logits_val, labels_val = self.loss_fn(
                    vision_embedding, text_embedding, splitted_data["val_mask"], deterministic_neg=True,
                )
                loss_test, logits_test, labels_test = self.loss_fn(
                    vision_embedding, text_embedding, splitted_data["test_mask"], deterministic_neg=True,
                )

            eval_output["embedding"] = embedding
            eval_output["logits"] = logits
            eval_output["loss_train"] = loss_train
            eval_output["loss_val"] = loss_val
            eval_output["loss_test"] = loss_test

            metric_train = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_train, labels=labels_train, suffix="train")
            metric_val = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_val, labels=labels_val, suffix="val")
            metric_test = compute_supervised_metrics(metrics=self.args.metrics, logits=logits_test, labels=labels_test, suffix="test")

            eval_output = {**eval_output, **metric_train, **metric_val, **metric_test}

            info = ""
            for key, val in eval_output.items():
                try:
                    info += f"\t{key}: {val:.4f}"
                except:
                    continue

            prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
            if not mute:
                print(prefix + info)
            return eval_output
        else:
            return self.override_evaluate(splitted_data, mute)

    def loss_fn(self, v_emb, t_emb, mask, deterministic_neg=False):
        v = v_emb[mask]
        t = t_emb[mask]
        if t.size(0) == 0:
            raise ValueError("Empty mask leads to zero samples; cannot compute loss.")

        labels_y = getattr(self.data, "y", None)
        if labels_y is None:
            masked_y = torch.zeros(v.size(0), dtype=torch.long, device=v.device)
        else:
            masked_y = labels_y[mask].to(v.device)

        if deterministic_neg:
            # Eval-time perturbation: prevent the model from trivially recovering its memorized
            # node-level identity vector. Generator is seeded by suffix-equivalent hash so the
            # noise is reproducible across runs while still distinct between train/val/test.
            noise_std = getattr(self.args, "match_eval_noise", self._EVAL_NOISE_STD)
            if noise_std > 0.0:
                g = torch.Generator(device=v.device).manual_seed(2026 + int(mask.sum().item()) % 9973)
                v_scale = v.std() + 1e-8
                t_scale = t.std() + 1e-8
                v = v + torch.randn(v.shape, generator=g, device=v.device) * (noise_std * v_scale)
                t = t + torch.randn(t.shape, generator=g, device=t.device) * (noise_std * t_scale)

        harden_ratio = 1.0 if deterministic_neg else getattr(self.args, "match_harden_ratio", self._TRAIN_HARDEN_RATIO)
        perm = self._build_class_aware_perm(masked_y, deterministic=deterministic_neg, harden_ratio=harden_ratio)
        t_neg = t[perm]

        logits_pos = (v * t).sum(dim=1)
        logits_neg = (v * t_neg).sum(dim=1)

        pos_labels = torch.ones_like(logits_pos).float().to(self.device)
        neg_labels = torch.zeros_like(logits_neg).float().to(self.device)
        labels = torch.cat([pos_labels, neg_labels], dim=0)
        logits = torch.cat([logits_pos, logits_neg], dim=0)
        loss = self.default_loss_fn(logits, labels)
        return loss, logits, labels

    def calculate_clip_score(self, image_embedding, text_embedding):
        img_norm = torch.linalg.norm(image_embedding)
        txt_norm = torch.linalg.norm(text_embedding)
        if img_norm == 0 or txt_norm == 0:
            return None
        image_embedding = image_embedding / img_norm
        text_embedding = text_embedding / txt_norm
        return 100.0 * torch.mm(image_embedding, text_embedding)

    # ----- properties (unchanged) -------------------------------------------
    @property
    def default_model(self):
        return load_node_edge_level_default_model(
            self.args, input_dim=self.num_feats, output_dim=self.num_global_classes,
            v_feat_dim=self.data.v_dim, t_feat_dim=self.data.t_dim,
            device=self.device, num_nodes=self.num_samples, client_id=self.client_id,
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
        return nn.BCEWithLogitsLoss()

    @property
    def default_train_val_test_split(self):
        if self.client_id is None and len(self.args.dataset_name) == 1:
            return None
        return self.args.dataset.train_ratio, self.args.dataset.val_ratio, self.args.dataset.test_ratio

    @property
    def train_val_test_path(self):
        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, f"modal_match", "default_split")
        else:
            split_dir = f"split_{self.args.train_val_test}"
            return osp.join(self.data_dir, f"modal_match", split_dir)

    def load_train_val_test_split(self):
        if self.client_id is None and len(self.args.dataset_name) == 1:
            glb_train = []
            glb_val = []
            glb_test = []
            for client_id in range(self.args.num_clients):
                glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{client_id}.pkl")
                glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{client_id}.pkl")
                glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{client_id}.pkl")

                with open(glb_train_path, 'rb') as file:
                    glb_train += pickle.load(file)
                with open(glb_val_path, 'rb') as file:
                    glb_val += pickle.load(file)
                with open(glb_test_path, 'rb') as file:
                    glb_test += pickle.load(file)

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

            if (osp.exists(train_path) and osp.exists(val_path) and osp.exists(test_path)
                and osp.exists(glb_train_path) and osp.exists(glb_val_path) and osp.exists(glb_test_path)):
                train_mask = torch.load(train_path)
                val_mask = torch.load(val_path)
                test_mask = torch.load(test_path)
            else:
                train_mask, val_mask, test_mask = self.local_subgraph_train_val_test_split(self.data, self.args.train_val_test)

                if not osp.exists(self.train_val_test_path):
                    os.makedirs(self.train_val_test_path)

                torch.save(train_mask, train_path)
                torch.save(val_mask, val_path)
                torch.save(test_mask, test_path)

                if len(self.args.dataset_name) == 1:
                    glb_train_id = []
                    glb_val_id = []
                    glb_test_id = []
                    for id_train in train_mask.nonzero():
                        glb_train_id.append(self.data.global_map[id_train.item()])
                    for id_val in val_mask.nonzero():
                        glb_val_id.append(self.data.global_map[id_val.item()])
                    for id_test in test_mask.nonzero():
                        glb_test_id.append(self.data.global_map[id_test.item()])
                    with open(glb_train_path, 'wb') as file:
                        pickle.dump(glb_train_id, file)
                    with open(glb_val_path, 'wb') as file:
                        pickle.dump(glb_val_id, file)
                    with open(glb_test_path, 'wb') as file:
                        pickle.dump(glb_test_id, file)

        self.train_mask = train_mask.to(self.device)
        self.val_mask = val_mask.to(self.device)
        self.test_mask = test_mask.to(self.device)

        self.splitted_data = {
            "data": self.data,
            "train_mask": self.train_mask,
            "val_mask": self.val_mask,
            "test_mask": self.test_mask,
        }

        self.processed_data = processing(
            args=self.args, splitted_data=self.splitted_data,
            processed_dir=self.data_dir, client_id=self.client_id,
        )

    def local_subgraph_train_val_test_split(self, local_subgraph, split, shuffle=True):
        num_nodes = local_subgraph.x.shape[0]

        if split == "default_split":
            train_, val_, test_ = self.default_train_val_test_split
        else:
            train_, val_, test_ = extract_floats(split)

        train_mask = idx_to_mask_tensor([], num_nodes)
        val_mask = idx_to_mask_tensor([], num_nodes)
        test_mask = idx_to_mask_tensor([], num_nodes)
        for class_i in range(local_subgraph.num_global_classes):
            class_i_node_mask = local_subgraph.y == class_i
            num_class_i_nodes = class_i_node_mask.sum()

            class_i_node_list = mask_tensor_to_idx(class_i_node_mask)
            if shuffle:
                np.random.shuffle(class_i_node_list)
            train_mask += idx_to_mask_tensor(
                class_i_node_list[: int(train_ * num_class_i_nodes)], num_nodes
            )
            val_mask += idx_to_mask_tensor(
                class_i_node_list[int(train_ * num_class_i_nodes): int((train_ + val_) * num_class_i_nodes)],
                num_nodes,
            )
            test_mask += idx_to_mask_tensor(
                class_i_node_list[int((train_ + val_) * num_class_i_nodes): min(
                    num_class_i_nodes, int((train_ + val_ + test_) * num_class_i_nodes)
                )],
                num_nodes,
            )

        train_mask = train_mask.bool()
        val_mask = val_mask.bool()
        test_mask = test_mask.bool()
        return train_mask, val_mask, test_mask
