import torch
import torch.nn as nn
import copy
import numpy as np
from typing import Dict, List, Optional
from mm_openfgl.flcore.base import BaseClient
from .pge import PGE
from .utils import (
    normalize_adj_tensor, match_loss, regularization
)
from .model import model_forward_logits_with_adj
import torch.nn.functional as F


config = {
    "reduction_rate": 0.8,  # keep more synthetic nodes for richer gradients
    "lr_feat": 5e-3,        # faster synth feature updates
    "lr_adj": 5e-3,         # faster adj updates
    "fedgm_batch_size": 256,  # larger batch for stabler gradients
    "dis_metric": "mse",
    "reg_weight": 1e-3,
    "local_loss_ratio": 0.7,
    "opti_pge_epoche": 6,
    "opti_x_epoche": 12,
    "opti_epoche": 120,  # more synth steps with higher lr
}

class FedGMClient(BaseClient):
    """Client for the FedGM (Federated Graph Matching) algorithm.

    FedGM synthesizes a compact local graph via gradient matching at round 0,
    then sends the synthetic graph to the server. On subsequent rounds, the
    client computes per-class gradients on real data and sends them for
    server-side global gradient matching. Features include moment matching
    to stabilize synthetic feature drift.
    """

    def __init__(self, cfg, client_id, data, data_dir, message_pool, device):
        """Initializes the FedGM client.

        Sets up the PGE (Parameterized Graph Estimator), synthetic graph
        placeholders, per-class gradient caches, and loss functions.

        Args:
            cfg: Configuration arguments containing hyperparameters.
            client_id: Unique identifier for this client.
            data: Local graph data assigned to this client.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super().__init__(cfg, client_id, data, data_dir, message_pool, device)
        self.cfg = dict(config)
        # allow runtime overrides via args
        self.cfg["opti_epoche"] = getattr(cfg, "fedgm_opti_epoche", self.cfg["opti_epoche"])
        self.cfg["opti_pge_epoche"] = getattr(cfg, "fedgm_opti_pge_epoche", self.cfg["opti_pge_epoche"])
        self.cfg["opti_x_epoche"] = getattr(cfg, "fedgm_opti_x_epoche", self.cfg["opti_x_epoche"])
        self.cfg["fedgm_batch_size"] = getattr(cfg, "fedgm_batch_size", self.cfg["fedgm_batch_size"])
        self.cfg["reduction_rate"] = getattr(cfg, "fedgm_reduction_rate", self.cfg["reduction_rate"])
        self.cfg["lr_feat"] = getattr(cfg, "fedgm_lr_feat", self.cfg["lr_feat"])
        self.cfg["lr_adj"] = getattr(cfg, "fedgm_lr_adj", self.cfg["lr_adj"])
        # use framework-provided model and data
        self.feat_data = self.task.data.x.to(self.device)
        self.num_feats = self.feat_data.shape[1]
        self.v_dim = getattr(self.task.data, "v_dim", None)
        self.t_dim = getattr(self.task.data, "t_dim", None)
        self.max_edges_per_node = getattr(cfg, "fedgm_max_edges_per_node", 64)

        self.pge = PGE(nfeat=self.num_feats, nnodes=0, device=self.device, args=cfg).to(self.device)
        self.pge.reset_parameters()

        self.class_dict2: Dict[int, List[int]] = None
        self.samplers = None
        self.cached_state: Optional[Dict[str, torch.Tensor]] = None
        self.syn_x: nn.Parameter = None
        self.syn_y: torch.Tensor = None
        self.syn_class_indices: Dict[int, List[int]] = {}
        self.num_syn_nodes: int = 0
        self.num_real_train_nodes: int = 0
        self.opt_epochs: int = 0
        self.best_loss: float = float('inf')
        self.best_syn_x: Optional[torch.Tensor] = None
        self.best_pge_state: Optional[List[torch.Tensor]] = None

        self.optimizer_feat: Optional[torch.optim.Adam] = None
        self.optimizer_pge: Optional[torch.optim.Adam] = None

        self.loss_fn = nn.NLLLoss()
        # keep default evaluate from task; no override required for FedGM client

    def fedgc_initialization(self):
        """Initializes the synthetic graph for local gradient matching.

        Determines the number of synthetic nodes based on the reduction rate,
        creates learnable synthetic features, generates balanced synthetic
        labels, and sets up optimizers for features and the PGE adjacency.
        """
        self.num_real_train_nodes = self.task.splitted_data["train_mask"].sum().item()
        # cache reduction rate so label synthesis uses the same value
        self.reduction_rate = self.cfg["reduction_rate"]
        self.num_syn_nodes = max(1, int(self.num_real_train_nodes * self.reduction_rate))

        self.syn_x = nn.Parameter(torch.FloatTensor(self.num_syn_nodes, self.num_feats).to(self.device))
        self.syn_x.data.copy_(torch.randn(self.syn_x.size()))

        self.pge.nnodes = self.num_syn_nodes

        self.syn_y = self.generate_labels_syn(self.task.splitted_data)

        lr_feat = self.cfg["lr_feat"]
        lr_adj = self.cfg["lr_adj"]
        self.optimizer_feat = torch.optim.Adam([self.syn_x], lr=lr_feat)
        self.optimizer_pge = torch.optim.Adam(self.pge.parameters(), lr=lr_adj)

    def generate_labels_syn(self, splitted_data: Dict) -> torch.Tensor:
        """Generates synthetic labels proportional to the real class distribution.

        Allocates synthetic nodes per class based on the reduction rate, ensuring
        each class has at least one node. Excess capacity is assigned to the
        majority class.

        Args:
            splitted_data: Dictionary containing 'data' and 'train_mask' keys.

        Returns:
            torch.Tensor: Long tensor of synthetic labels on the client device.
        """
        from collections import Counter
        labels_train = splitted_data["data"].y[splitted_data["train_mask"]]
        labels_train = labels_train.tolist()
        counter = Counter(labels_train)
        num_class_dict: Dict[int, int] = {}
        sum_ = 0
        labels_syn = []
        self.syn_class_indices = {}

        max_class_index = None
        max_class_count = 0
        for c, num in counter.items():
            if num > max_class_count:
                max_class_count = num
                max_class_index = c

        # align label synthesis with the reduction rate used for synthetic node count
        red = self.cfg["reduction_rate"]

        for c, num in counter.items():
            remaining = max(self.num_syn_nodes - sum_, 0)
            if remaining == 0:
                num_class_dict[c] = 0
                continue
            num_class = min(int(num * red), remaining)
            if num_class < 1:
                num_class_dict[c] = 0
                continue
            num_class_dict[c] = num_class
            sum_ += num_class
            self.syn_class_indices[c] = [len(labels_syn), len(labels_syn) + num_class]
            labels_syn += [c] * num_class

        if len(labels_syn) < self.num_syn_nodes:
            additional_num = self.num_syn_nodes - len(labels_syn)
            if max_class_index is None:
                max_class_index = 0
            # extend the majority class to fill the gap
            self.syn_class_indices[max_class_index] = [
                self.syn_class_indices.get(max_class_index, [len(labels_syn), len(labels_syn)])[0],
                self.syn_class_indices.get(max_class_index, [len(labels_syn), len(labels_syn)])[1] + additional_num
            ]
            labels_syn += [max_class_index] * additional_num
            num_class_dict[max_class_index] = num_class_dict.get(max_class_index, 0) + additional_num

        # guard against accidental overshoot if rounding pushed us past num_syn_nodes
        if len(labels_syn) > self.num_syn_nodes:
            labels_syn = labels_syn[:self.num_syn_nodes]
            # rebuild syn_class_indices based on truncated labels
            self.syn_class_indices = {}
            idx = 0
            for c in sorted(set(labels_syn)):
                count = labels_syn.count(c)
                self.syn_class_indices[c] = [idx, idx + count]
                idx += count
            # update class counts
            num_class_dict = {c: labels_syn.count(c) for c in num_class_dict.keys()}

        self.num_class_dict = num_class_dict
        return torch.LongTensor(labels_syn).to(self.device)

    def get_syn_x_initialize(self, splitted_data: Dict) -> torch.Tensor:
        """Initializes synthetic features by sampling real training node features.

        For each class, selects real training nodes matching the synthetic label
        count (with replacement if needed) and returns their features.

        Args:
            splitted_data: Dictionary containing 'data' and 'train_mask' keys.

        Returns:
            torch.Tensor: Initial synthetic feature matrix.
        """
        from collections import Counter
        counter = Counter(self.syn_y.cpu().numpy())
        idx_selected = []

        for c in range(self.task.num_global_classes):
            tmp = torch.nonzero(
                (splitted_data["data"].y == c) & splitted_data["train_mask"]
            ).squeeze().tolist()
            if type(tmp) != list:
                tmp = [tmp]
            if len(tmp) < counter[c]:
                tmp.extend(np.random.choice(tmp, counter[c] - len(tmp)))
            np.random.shuffle(tmp)
            idx_selected.extend(tmp[:counter[c]])

        idx_selected = np.array(idx_selected).reshape(-1)
        return self.feat_data[idx_selected]

    def get_gradient(self, splitted_data: Dict):
        """Computes per-class gradients on real graph data.

        For each class, selects training nodes (up to batch_size), performs a
        forward pass through the model with the full adjacency, and computes
        gradients of the NLL loss w.r.t. model parameters.

        Args:
            splitted_data: Dictionary containing 'data' and 'train_mask' keys.
        """
        self.local_class_gradient: Dict[int, List[torch.Tensor]] = {}
        real_x = self.feat_data
        edge_index = splitted_data["data"].edge_index.to(self.device)
        real_y = splitted_data["data"].y.to(self.device)

        # build per-class index cache
        if self.class_dict2 is None:
            self.class_dict2 = {}
            for c in range(self.task.num_global_classes):
                mask = ((splitted_data["data"].y == c) & splitted_data["train_mask"]).to(self.device)
                idx = torch.nonzero(mask).squeeze().tolist()
                if not isinstance(idx, list):
                    idx = [idx]
                self.class_dict2[c] = idx

        batch_size = self.cfg["fedgm_batch_size"]
        for c in range(self.task.num_global_classes):
            idx_list = self.class_dict2.get(c, [])
            if len(idx_list) == 0:
                continue
            sel = torch.tensor(idx_list, device=self.device)
            if sel.numel() > batch_size:
                perm = torch.randperm(sel.numel(), device=self.device)[:batch_size]
                sel = sel[perm]
            # recompute logits per class to avoid retain_graph issues
            with torch.no_grad():
                N = real_x.size(0)
                adj = torch.zeros((N, N), device=self.device)
                adj[edge_index[0], edge_index[1]] = 1.0
                adj = normalize_adj_tensor(adj, sparse=False, norm_type="sym")
            log_probs = model_forward_logits_with_adj(
                self.task.model,
                real_x,
                adj,
                v_dim=self.v_dim,
                t_dim=self.t_dim,
                max_edges_per_node=self.max_edges_per_node,
            )
            loss = self.loss_fn(log_probs[sel], real_y[sel])
            grads = torch.autograd.grad(loss, self.task.model.parameters(), allow_unused=True)
            grads = [g.detach().clone() if g is not None else torch.zeros_like(p) for g, p in zip(grads, self.task.model.parameters())]
            self.local_class_gradient[c] = grads

    def gradient_match(self, splitted_data: Dict, global_class_gradient: Dict, is_global: bool = False):
        """Performs one gradient matching step to optimize the synthetic graph.

        Matches gradients from the synthetic graph against target gradients
        (local or global) to update synthetic features and PGE adjacency.
        Includes regularization on the synthetic adjacency and feature moment
        matching to reduce drift from real feature distributions.

        Args:
            splitted_data: Dictionary containing 'data' and 'train_mask' keys.
            global_class_gradient: Per-class aggregated gradients from the server
                (used when is_global=True).
            is_global: If True, matches against global gradients; otherwise uses
                local gradients.
        """
        syn_x, pge, syn_y = self.syn_x, self.pge, self.syn_y
        adj_syn = pge(syn_x)
        adj_syn_norm = normalize_adj_tensor(adj_syn, sparse=False, norm_type="sym")

        total_loss = torch.tensor(0.0, device=self.device)
        dis_metric = self.cfg["dis_metric"]
        reg_weight = self.cfg["reg_weight"]
        local_loss_ratio = self.cfg["local_loss_ratio"]
        recon_loss_fn = nn.SmoothL1Loss()

        for c in range(self.task.num_global_classes):
            if c not in self.syn_class_indices:
                continue
            ind = self.syn_class_indices[c]
            syn_x_c = syn_x[ind[0]:ind[1]]
            syn_y_c = syn_y[ind[0]:ind[1]]
            adj_syn_c = adj_syn_norm[ind[0]:ind[1], ind[0]:ind[1]]

            pred_syn = model_forward_logits_with_adj(
                self.task.model,
                syn_x_c,
                adj_syn_c,
                v_dim=self.v_dim,
                t_dim=self.t_dim,
                max_edges_per_node=self.max_edges_per_node,
            )
            loss_syn = self.loss_fn(pred_syn, syn_y_c)
            grad_syn = torch.autograd.grad(loss_syn, self.task.model.parameters(), create_graph=True, allow_unused=True)
            grad_syn = [g if g is not None else torch.zeros_like(p) for g, p in zip(grad_syn, self.task.model.parameters())]

            if is_global and c in global_class_gradient:
                grad_target = global_class_gradient[c]
                loss_match = match_loss(grad_syn, grad_target, dis_metric=dis_metric, device=self.device)
                loss_match = local_loss_ratio * loss_match
            else:
                grad_target = self.local_class_gradient.get(c, [])
                if not grad_target:
                    continue
                loss_match = match_loss(grad_syn, grad_target, dis_metric=dis_metric, device=self.device)

            loss_reg = regularization(adj_syn_c, syn_y_c, reg_type="combo", device=self.device) * reg_weight
            # add feature moment matching to stabilize synthetic feature drift
            real_mask = (self.task.data.y == c) & self.task.splitted_data["train_mask"]
            if real_mask.any():
                real_mean = self.feat_data[real_mask].mean(dim=0)
                syn_mean = syn_x_c.mean(dim=0)
                recon_loss = recon_loss_fn(syn_mean, real_mean) * 0.1
            else:
                recon_loss = 0.0
            total_loss += (loss_match + loss_reg + recon_loss) * (self.num_class_dict[c] / max(self.num_class_dict.values()))

        self.optimizer_feat.zero_grad()
        self.optimizer_pge.zero_grad()
        total_loss.backward()

        opti_pge_epoche = self.cfg["opti_pge_epoche"]
        opti_x_epoche = self.cfg["opti_x_epoche"]
        if self.opt_epochs % (opti_pge_epoche + opti_x_epoche) < opti_pge_epoche:
            self.optimizer_pge.step()
        else:
            self.optimizer_feat.step()
        self.opt_epochs += 1

        if total_loss.item() < self.best_loss:
            self.best_loss = total_loss.item()
            self.best_syn_x = copy.deepcopy(syn_x)
            self.best_pge_state = copy.deepcopy(list(pge.parameters()))

    def execute(self):
        """Executes the FedGM client-side procedure for one communication round.

        At round 0: initializes the synthetic graph and optimizes it locally
        via gradient matching for multiple epochs.
        At subsequent rounds: synchronizes with the global model from the server
        and computes per-class gradients on real data.
        """
        round_id = self.message_pool.get("round", 0)
        if round_id == 0:
            # initialize and optimize synthetic graph locally
            self.fedgc_initialization()
            for _ in range(self.cfg["opti_epoche"]):
                # compute local gradient per class and match
                self.get_gradient(self.task.splitted_data)
                self.global_class_gradient = {}
                self.gradient_match(self.task.splitted_data, self.global_class_gradient, is_global=False)
        else:
            # sync from server
            with torch.no_grad():
                for lp, gp in zip(self.task.model.parameters(), self.message_pool["server"]["weight"]):
                    lp.data.copy_(gp.to(self.device))
            self.get_gradient(self.task.splitted_data)

    def send_message(self):
        """Sends local information to the server via the message pool.

        At round 0: sends the optimized synthetic graph (features, labels,
        PGE state, class indices) for global graph assembly.
        At subsequent rounds: sends per-class gradients and class counts
        for server-side gradient matching.
        """
        if self.message_pool["round"] == 0:
            self.message_pool[f"client_{self.client_id}"] = {
                "syn_x": self.best_syn_x,
                "syn_y": self.syn_y,
                "pge": self.best_pge_state,
                "num_syn_nodes": self.num_syn_nodes,
                "local_syn_class_indices": self.syn_class_indices,
                "client_id": self.client_id,
                "num_samples": self.task.num_samples,
                "local_loss": self.best_loss
            }
        else:
            self.message_pool[f"client_{self.client_id}"] = {
                "local_class_gradient": self.local_class_gradient,
                "local_num_class_dict": self.num_class_dict,
                "client_id": self.client_id,
                "num_samples": self.task.num_samples,
                "local_loss": self.best_loss
            }

    # use default evaluate from task
