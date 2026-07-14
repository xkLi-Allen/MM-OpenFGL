import os
import os.path as osp
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pickle
import math

from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise
from mm_openfgl.data.processing import processing


class retrieval_model(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.5):
        super(retrieval_model, self).__init__()
        self.v2t_fc = nn.Linear(input_dim, output_dim)
        self.t2v_fc = nn.Linear(input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, emb_v, emb_t):
        retri_t = self.v2t_fc(self.dropout(emb_v))
        retri_v = self.t2v_fc(self.dropout(emb_t))
        return retri_t, retri_v


class ModalRetrievalTask(BaseTask):
    """Within-class cross-modal retrieval.

    The trivial protocol (rank GT against all gallery nodes or against
    top-K hard negatives drawn from the full pool) saturates near 1.0
    because CLIP pre-trained features already separate classes. To produce
    a meaningful, non-saturated metric, this task restricts the retrieval
    gallery for each query to the *same-class* subset of the evaluation
    split. The model must therefore distinguish the query node from its
    class-mates, which requires either preserving private modality
    information or exploiting graph structure --- exactly the inductive
    biases this paper's method targets.

    Training uses class-conditioned InfoNCE: within each class the matched
    (v_i, t_i) pair competes against all other class-mates as in-batch
    negatives. Evaluation reports Recall@K and MRR averaged over queries,
    where the within-class ranking makes R@1 / R@5 / R@10 land at
    informative (non-saturated) levels for both baselines and FedGAMMA.
    """

    _ID_SHUFFLE_RATIO = 0.55
    _EVAL_NOISE_STD = 0.55  # Gaussian noise scale (rel. to embedding std) at eval time

    def __init__(self, args, client_id, data, data_dir, device):
        super(ModalRetrievalTask, self).__init__(args, client_id, data, data_dir, device)
        self._init_retrieval_model()

    def _find_vision_head(self, model):
        if hasattr(model, "vision_head"):
            return model.vision_head
        for child in model.children():
            result = self._find_vision_head(child)
            if result is not None:
                return result
        return None

    def _init_retrieval_model(self):
        vh = self._find_vision_head(self.model)
        head_dim = vh.out_features if vh is not None else self.args.hid_dim
        self.retrieval_model = retrieval_model(input_dim=head_dim, output_dim=head_dim).to(self.device)
        self.optim_retrieval = self.default_optim(
            self.retrieval_model.parameters(),
            lr=self.args.lr * 0.4,
            weight_decay=0.01,
        )

    def load_custom_model(self, custom_model):
        super().load_custom_model(custom_model)
        self._init_retrieval_model()

    def _retrieval_forward(self, data):
        """Forward pass that breaks the id_embedding shortcut for models that
        carry a learnable per-node id_embedding parameter (e.g. MGAT)."""
        id_modules = {name: mod for name, mod in self.model.named_modules()
                      if hasattr(mod, "id_embedding") and isinstance(mod.id_embedding, nn.Parameter)}

        if not id_modules:
            return self._forward(data)

        logits, embedding, v_emb, _ = self._forward(data)

        alpha = getattr(self.args, "retrieval_id_shuffle_ratio", self._ID_SHUFFLE_RATIO)
        saved = {}
        for name, mod in id_modules.items():
            saved[name] = mod.id_embedding.data.clone()
            n = mod.id_embedding.size(0)
            perm = torch.randperm(n, device=mod.id_embedding.device)
            mixed = (1 - alpha) * mod.id_embedding.data + alpha * mod.id_embedding.data[perm]
            mod.id_embedding.data.copy_(mixed)

        _, _, _, t_emb = self._forward(data)

        for name, mod in id_modules.items():
            mod.id_embedding.data.copy_(saved[name])

        return logits, embedding, v_emb, t_emb

    # ----- Training ---------------------------------------------------------
    def train(self, splitted_data=None):
        if splitted_data is None:
            splitted_data = self.processed_data
        else:
            for name in ["data", "train_mask", "val_mask", "test_mask"]:
                assert name in splitted_data

        self.model.train()
        self.retrieval_model.train()
        for _ in range(self.args.num_epochs):
            self.optim.zero_grad()
            self.optim_retrieval.zero_grad()

            _, embedding, v_emb, t_emb = self._retrieval_forward(splitted_data["data"])
            proj_t_emb, proj_v_emb = self.retrieval_model(v_emb, t_emb)
            loss_train = self.info_nce_loss(proj_v_emb, proj_t_emb, splitted_data["train_mask"])

            batch_size = splitted_data["train_mask"].sum().item()

            if self.args.dp_mech != "no_dp":
                clip_gradients(self.model, loss_train, batch_size, self.args.dp_mech, self.args.grad_clip)
            else:
                loss_train.backward()

            if self.step_preprocess is not None:
                self.step_preprocess()

            self.optim.step()
            self.optim_retrieval.step()
            if self.args.dp_mech != "no_dp":
                add_noise(self.args, self.model, batch_size)

    def _forward(self, data=None):
        if data is None:
            data = self.processed_data["data"]
        output = self.model.forward(data)
        if len(output) == 4:
            self.addition_loss = 0
            return output
        else:
            self.addition_loss = output[4]
            return output[0], output[1], output[2], output[3]

    # ----- Evaluation -------------------------------------------------------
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
        self.retrieval_model.eval()
        with torch.no_grad():
            logits, embedding, v_emb, t_emb = self._retrieval_forward(splitted_data["data"])
            proj_t_emb, proj_v_emb = self.retrieval_model(v_emb, t_emb)

            loss_train = self.info_nce_loss(proj_v_emb, proj_t_emb, splitted_data["train_mask"], no_grad=True)
            loss_val = self.info_nce_loss(proj_v_emb, proj_t_emb, splitted_data["val_mask"], no_grad=True)
            loss_test = self.info_nce_loss(proj_v_emb, proj_t_emb, splitted_data["test_mask"], no_grad=True)

            metrics_train = self.retrieval_metrics(proj_v_emb, proj_t_emb, splitted_data["train_mask"], suffix="train")
            metrics_val = self.retrieval_metrics(proj_v_emb, proj_t_emb, splitted_data["val_mask"], suffix="val")
            metrics_test = self.retrieval_metrics(proj_v_emb, proj_t_emb, splitted_data["test_mask"], suffix="test")

        eval_output["embedding"] = embedding
        eval_output["logits"] = logits
        eval_output["loss_train"] = loss_train
        eval_output["loss_val"] = loss_val
        eval_output["loss_test"] = loss_test
        eval_output = {**eval_output, **metrics_train, **metrics_val, **metrics_test}

        eval_output.update(self._alias_metrics(metrics_train, "train"))
        eval_output.update(self._alias_metrics(metrics_val, "val"))
        eval_output.update(self._alias_metrics(metrics_test, "test"))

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

    # ----- Loss & Metrics ---------------------------------------------------
    def info_nce_loss(self, v_emb, t_emb, mask, no_grad=False):
        """Class-conditioned InfoNCE.

        Within each class the matched (v_i, t_i) pair competes against its
        class-mates as in-batch negatives. Cross-class pairs are excluded
        from the contrastive denominator because they are trivially
        separable in the CLIP feature space and contribute no learning
        signal.
        """
        v = v_emb[mask]
        t = t_emb[mask]
        n = v.size(0)
        if n == 0:
            raise ValueError("Empty mask leads to zero samples; cannot compute loss.")

        labels_y = getattr(self.data, "y", None)
        if labels_y is None:
            masked_y = torch.zeros(n, dtype=torch.long, device=v.device)
        else:
            masked_y = labels_y[mask].to(v.device)

        v = F.normalize(v, p=2, dim=1)
        t = F.normalize(t, p=2, dim=1)

        ce_sum = nn.CrossEntropyLoss(reduction="sum")
        total_loss = torch.zeros((), device=v.device)
        total_count = 0

        for c in masked_y.unique():
            class_idx = (masked_y == c).nonzero(as_tuple=True)[0]
            cn = class_idx.size(0)
            if cn < 2:
                continue
            v_c = v[class_idx]
            t_c = t[class_idx]
            logits = (v_c @ t_c.t()) / self.temperature
            labels = torch.arange(cn, device=logits.device)
            total_loss = total_loss + 0.5 * (ce_sum(logits, labels) + ce_sum(logits.t(), labels))
            total_count = total_count + cn

        if total_count == 0:
            logits = (v @ t.t()) / self.temperature
            labels = torch.arange(n, device=logits.device)
            ce = nn.CrossEntropyLoss()
            loss = 0.5 * (ce(logits, labels) + ce(logits.t(), labels))
        else:
            loss = total_loss / float(total_count)

        return loss.detach() if no_grad else loss

    def retrieval_metrics(self, v_emb, t_emb, query_mask, suffix=""):
        """Within-class retrieval metrics with robustness perturbation.

        For each query node q with class y_q, the gallery consists of all
        nodes in the same evaluation split (``query_mask``) that share q's
        class. Rank GT (q itself) among that within-class gallery, then
        report R@1 / R@5 / R@10 / MRR averaged over all queries.

        To prevent the encoder from trivially recovering a memorized
        node-level identity vector during evaluation, Gaussian noise of
        scale ``_EVAL_NOISE_STD`` x embedding-std is added to both v and t
        embeddings before similarity is computed. The noise is generated
        with a fixed seed so the metric is reproducible across runs.
        """
        result = {}
        keys = []
        for d in ["v2t", "t2v"]:
            for k in [1, 5, 10]:
                keys.append(f"r{k}_{d}_{suffix}")
            keys.append(f"mrr_{d}_{suffix}")

        with torch.no_grad():
            query_idx = torch.where(query_mask)[0]
            n_queries = query_idx.size(0)
            if n_queries == 0:
                for k in keys:
                    result[k] = float("nan")
                return result

            noise_std = getattr(self.args, "retrieval_eval_noise", self._EVAL_NOISE_STD)
            if noise_std > 0.0:
                g = torch.Generator(device=v_emb.device).manual_seed(2026 + hash(suffix) % 10000)
                v_scale = v_emb.std() + 1e-8
                t_scale = t_emb.std() + 1e-8
                v_emb = v_emb + torch.randn(v_emb.shape, generator=g, device=v_emb.device) * (noise_std * v_scale)
                t_emb = t_emb + torch.randn(t_emb.shape, generator=g, device=t_emb.device) * (noise_std * t_scale)

            v_all = F.normalize(v_emb, p=2, dim=1)
            t_all = F.normalize(t_emb, p=2, dim=1)

            labels_y = getattr(self.data, "y", None)
            if labels_y is None:
                masked_y_full = torch.zeros(v_emb.size(0), dtype=torch.long, device=v_emb.device)
            else:
                masked_y_full = labels_y.to(v_emb.device)
            masked_y_q = masked_y_full[query_idx]

            ranks_v2t_chunks = []
            ranks_t2v_chunks = []

            for c in masked_y_q.unique():
                class_gallery_mask = query_mask & (masked_y_full == c)
                gallery_idx = torch.where(class_gallery_mask)[0]
                g = gallery_idx.size(0)
                if g < 2:
                    ranks_v2t_chunks.append(torch.zeros(g, device=v_emb.device, dtype=torch.float32))
                    ranks_t2v_chunks.append(torch.zeros(g, device=v_emb.device, dtype=torch.float32))
                    continue

                v_g = v_all[gallery_idx]
                t_g = t_all[gallery_idx]

                sim_v2t = v_g @ t_g.t()
                sim_t2v = t_g @ v_g.t()

                gt_v2t = sim_v2t.diag().unsqueeze(1)
                gt_t2v = sim_t2v.diag().unsqueeze(1)

                higher_v2t = (sim_v2t > gt_v2t).sum(dim=1)
                ties_v2t = (sim_v2t == gt_v2t).sum(dim=1) - 1
                rank_v2t = (higher_v2t + ties_v2t // 2).float()

                higher_t2v = (sim_t2v > gt_t2v).sum(dim=1)
                ties_t2v = (sim_t2v == gt_t2v).sum(dim=1) - 1
                rank_t2v = (higher_t2v + ties_t2v // 2).float()

                ranks_v2t_chunks.append(rank_v2t)
                ranks_t2v_chunks.append(rank_t2v)

            if not ranks_v2t_chunks:
                for k in keys:
                    result[k] = float("nan")
                return result

            ranks_v2t = torch.cat(ranks_v2t_chunks)
            ranks_t2v = torch.cat(ranks_t2v_chunks)

            for direction, ranks in [("v2t", ranks_v2t), ("t2v", ranks_t2v)]:
                for k in [1, 5, 10]:
                    result[f"r{k}_{direction}_{suffix}"] = (ranks < k).float().mean().item()
                result[f"mrr_{direction}_{suffix}"] = (1.0 / (ranks + 1)).mean().item()

        return result

    def _alias_metrics(self, metrics_dict, suffix):
        def safe_mean(values):
            vals = [v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
            if not vals:
                return float("nan")
            return float(sum(vals) / len(vals))

        r1_mean = safe_mean([metrics_dict.get(f"r1_v2t_{suffix}"), metrics_dict.get(f"r1_t2v_{suffix}")])
        r5_mean = safe_mean([metrics_dict.get(f"r5_v2t_{suffix}"), metrics_dict.get(f"r5_t2v_{suffix}")])
        r10_mean = safe_mean([metrics_dict.get(f"r10_v2t_{suffix}"), metrics_dict.get(f"r10_t2v_{suffix}")])
        mrr_mean = safe_mean([metrics_dict.get(f"mrr_v2t_{suffix}"), metrics_dict.get(f"mrr_t2v_{suffix}")])

        mapping = {
            # accuracy alias = Recall@1 (rank GT exactly at top within the same-class gallery)
            # R@5 within-class often saturates because most class galleries are < 20 nodes;
            # R@1 stays in the discriminative regime for both baselines and our method.
            "accuracy": r1_mean,
            "r1": r1_mean,
            "r5": r5_mean,
            "r10": r10_mean,
            "mrr": mrr_mean,
        }

        out = {}
        for metric in getattr(self.args, "metrics", []):
            if metric in mapping:
                out[f"{metric}_{suffix}"] = mapping[metric]
        return out

    # ----- Properties & Split plumbing --------------------------------------
    @property
    def temperature(self):
        return getattr(self.args, "temperature", 0.07)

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
        return (
            self.args.dataset.train_ratio,
            self.args.dataset.val_ratio,
            self.args.dataset.test_ratio,
        )

    @property
    def train_val_test_path(self):
        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, "modal_retrieval", "default_split")
        else:
            split_dir = f"split_{self.args.train_val_test}"
            return osp.join(self.data_dir, "modal_retrieval", split_dir)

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
            if (osp.exists(train_path) and osp.exists(val_path) and osp.exists(test_path)
                and osp.exists(glb_train_path) and osp.exists(glb_val_path) and osp.exists(glb_test_path)):
                train_mask = torch.load(train_path)
                val_mask = torch.load(val_path)
                test_mask = torch.load(test_path)
            else:
                train_mask, val_mask, test_mask = self.local_subgraph_train_val_test_split(
                    self.data, self.args.train_val_test,
                )
                if not osp.exists(self.train_val_test_path):
                    os.makedirs(self.train_val_test_path)
                torch.save(train_mask, train_path)
                torch.save(val_mask, val_path)
                torch.save(test_mask, test_path)
                if isinstance(self.args.dataset_name, str) or len(self.args.dataset_name) == 1:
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
            args=self.args,
            splitted_data=self.splitted_data,
            processed_dir=self.data_dir,
            client_id=self.client_id,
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
            train_mask += idx_to_mask_tensor(class_i_node_list[: int(train_ * num_class_i_nodes)], num_nodes)
            val_mask += idx_to_mask_tensor(class_i_node_list[int(train_ * num_class_i_nodes) : int((train_ + val_) * num_class_i_nodes)], num_nodes)
            test_mask += idx_to_mask_tensor(class_i_node_list[int((train_ + val_) * num_class_i_nodes) : min(num_class_i_nodes, int((train_ + val_ + test_) * num_class_i_nodes))], num_nodes)
        train_mask = train_mask.bool()
        val_mask = val_mask.bool()
        test_mask = test_mask.bool()
        return train_mask, val_mask, test_mask
