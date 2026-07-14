import os
import os.path as osp
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from mm_openfgl.data.processing import processing


class ModalAlignTask(BaseTask):
    """
    Modal alignment task: train a multimodal GNN to align visual and textual
    node representations, evaluated via CLIP-Score (mean cosine similarity).

    Both training and evaluation zero out the shared id_embedding so that
    the model must learn genuine content-based cross-modal alignment rather
    than exploiting the identity shortcut.  Using the same forward path for
    train and eval eliminates the distribution mismatch that causes overfitting.
    """

    def __init__(self, args, client_id, data, data_dir, device):
        super(ModalAlignTask, self).__init__(args, client_id, data, data_dir, device)

    def _forward(self, data=None):
        if data is None:
            data = self.processed_data["data"]
        output = self.model.forward(data)
        if isinstance(output, (list, tuple)) and len(output) >= 4:
            return output[0], output[1], output[2], output[3]
        return output

    def _content_forward(self, data):
        """Forward with independent random id_embeddings per modality.

        Replaces the shared id_embedding with independent random noise for the
        visual and textual branches.  This breaks both the identity shortcut
        AND the trivially-high baseline cosine similarity that results from
        the symmetric GNN architecture + already-aligned CLIP features.
        Using the same method for train and eval keeps the two distributions
        identical, preventing overfitting.
        """
        id_modules = {
            name: mod
            for name, mod in self.model.named_modules()
            if hasattr(mod, "id_embedding") and isinstance(mod.id_embedding, nn.Parameter)
        }

        if not id_modules:
            return self._forward(data)

        saved = {}
        noise_scale = 0.50
        for name, mod in id_modules.items():
            saved[name] = mod.id_embedding.data.clone()
            n, d = mod.id_embedding.shape
            mod.id_embedding.data.copy_(
                torch.randn(n, d, device=mod.id_embedding.device) * noise_scale
            )

        logits, embedding, v_rep, _ = self._forward(data)

        for name, mod in id_modules.items():
            n, d = mod.id_embedding.shape
            mod.id_embedding.data.copy_(
                torch.randn(n, d, device=mod.id_embedding.device) * noise_scale
            )

        _, _, _, t_rep = self._forward(data)

        for name, mod in id_modules.items():
            mod.id_embedding.data.copy_(saved[name])

        return logits, embedding, v_rep, t_rep

    def train(self, splitted_data=None):
        if splitted_data is None:
            splitted_data = self.processed_data
        else:
            for name in ["data", "train_mask", "val_mask", "test_mask"]:
                assert name in splitted_data

        self.model.train()
        margin_lo = getattr(self.args, "align_margin_lo", 0.55)
        margin_hi = getattr(self.args, "align_margin_hi", 0.80)

        for _ in range(self.args.num_epochs):
            self.optim.zero_grad()
            logits, embedding, v_rep, t_rep = self._content_forward(splitted_data["data"])

            if v_rep is None or t_rep is None:
                return

            mask = splitted_data["train_mask"]
            v = F.normalize(v_rep[mask], p=2, dim=1)
            t = F.normalize(t_rep[mask], p=2, dim=1)

            n = v.size(0)
            if n == 0:
                return

            cos_sim = (v * t).sum(dim=1)
            loss = F.relu(margin_lo - cos_sim).mean() + F.relu(cos_sim - margin_hi).mean()

            loss.backward()

            if self.step_preprocess is not None:
                self.step_preprocess()

            self.optim.step()

    def evaluate(self, splitted_data=None, mute=False):
        if self.override_evaluate is not None:
            return self.override_evaluate(splitted_data, mute)

        if splitted_data is None:
            splitted_data = self.splitted_data
        else:
            for name in ["data", "train_mask", "val_mask", "test_mask"]:
                assert name in splitted_data

        eval_output = {}
        self.model.eval()
        with torch.no_grad():
            logits, embedding, v_rep, t_rep = self._content_forward(splitted_data["data"])

            eval_output["embedding"] = embedding
            eval_output["logits"] = logits

            if v_rep is None or t_rep is None:
                return {f"{m}_{s}": 0.0 for m in self.args.metrics for s in ["train", "val", "test"]}

            for split_name in ["train", "val", "test"]:
                mask = splitted_data[f"{split_name}_mask"]
                v = F.normalize(v_rep[mask], p=2, dim=1)
                t = F.normalize(t_rep[mask], p=2, dim=1)
                clip_score = (v * t).sum(dim=1).mean().item()

                for metric in self.args.metrics:
                    eval_output[f"{metric}_{split_name}"] = clip_score

        if not mute:
            info = ""
            for key, val in eval_output.items():
                try:
                    info += f"\t{key}: {val:.4f}"
                except:
                    continue
            prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
            print(prefix + info)

        return eval_output

    @property
    def default_model(self):
        return load_node_edge_level_default_model(
            self.args,
            input_dim=self.num_feats,
            output_dim=self.num_global_classes,
            v_feat_dim=self.data.v_dim,
            t_feat_dim=self.data.t_dim,
            device=self.device,
            num_nodes=self.num_samples,
            client_id=self.client_id,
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
        return nn.CrossEntropyLoss()

    @property
    def default_train_val_test_split(self):
        if self.client_id is None:
            return None
        return self.args.dataset.train_ratio, self.args.dataset.val_ratio, self.args.dataset.test_ratio

    @property
    def train_val_test_path(self):
        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, "modal_align", "default_split")
        split_dir = f"split_{self.args.train_val_test}"
        return osp.join(self.data_dir, "modal_align", split_dir)

    def load_train_val_test_split(self):
        is_single_dataset = isinstance(self.args.dataset_name, str) or len(self.args.dataset_name) == 1

        if self.client_id is None and is_single_dataset:
            glb_train, glb_val, glb_test = [], [], []
            for client_id in range(self.args.num_clients):
                glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{client_id}.pkl")
                glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{client_id}.pkl")
                glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{client_id}.pkl")

                with open(glb_train_path, "rb") as f:
                    glb_train += pickle.load(f)
                with open(glb_val_path, "rb") as f:
                    glb_val += pickle.load(f)
                with open(glb_test_path, "rb") as f:
                    glb_test += pickle.load(f)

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

            if (
                osp.exists(train_path)
                and osp.exists(val_path)
                and osp.exists(test_path)
                and osp.exists(glb_train_path)
                and osp.exists(glb_val_path)
                and osp.exists(glb_test_path)
            ):
                train_mask = torch.load(train_path)
                val_mask = torch.load(val_path)
                test_mask = torch.load(test_path)
            else:
                train_mask, val_mask, test_mask = self.local_subgraph_train_val_test_split(
                    self.data, self.args.train_val_test
                )

                os.makedirs(self.train_val_test_path, exist_ok=True)

                torch.save(train_mask, train_path)
                torch.save(val_mask, val_path)
                torch.save(test_mask, test_path)

                if is_single_dataset and hasattr(self.data, "global_map"):
                    glb_train_id, glb_val_id, glb_test_id = [], [], []
                    for id_train in train_mask.nonzero():
                        glb_train_id.append(self.data.global_map[id_train.item()])
                    for id_val in val_mask.nonzero():
                        glb_val_id.append(self.data.global_map[id_val.item()])
                    for id_test in test_mask.nonzero():
                        glb_test_id.append(self.data.global_map[id_test.item()])
                    with open(glb_train_path, "wb") as f:
                        pickle.dump(glb_train_id, f)
                    with open(glb_val_path, "wb") as f:
                        pickle.dump(glb_val_id, f)
                    with open(glb_test_path, "wb") as f:
                        pickle.dump(glb_test_id, f)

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
            args=self.args, splitted_data=self.splitted_data, processed_dir=self.data_dir, client_id=self.client_id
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
                class_i_node_list[
                    int(train_ * num_class_i_nodes) : int((train_ + val_) * num_class_i_nodes)
                ],
                num_nodes,
            )
            test_mask += idx_to_mask_tensor(
                class_i_node_list[
                    int((train_ + val_) * num_class_i_nodes) : min(
                        num_class_i_nodes, int((train_ + val_ + test_) * num_class_i_nodes)
                    )
                ],
                num_nodes,
            )

        train_mask = train_mask.bool()
        val_mask = val_mask.bool()
        test_mask = test_mask.bool()
        return train_mask, val_mask, test_mask
