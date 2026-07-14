import torch
import torch.nn as nn
import copy
from typing import Dict, List, Optional
from mm_openfgl.flcore.base import BaseServer
from .pge import PGE
from .utils import normalize_adj_tensor, match_loss, regularization
from .model import model_forward_logits_with_adj
import torch.nn.functional as F


class FedGMServer(BaseServer):
    """Server for the FedGM (Federated Graph Matching) algorithm.

    At round 0, assembles a global synthetic graph by concatenating client
    synthetic graphs. On subsequent rounds, aggregates per-class gradients
    from clients and performs gradient matching to refine the global synthetic
    graph. The global model is trained on the synthetic graph and broadcast
    to clients each round.
    """

    def __init__(self, cfg, global_data, data_dir, message_pool, device):
        """Initializes the FedGM server.

        Sets up the PGE adjacency generator, placeholders for the global
        synthetic graph, gradient aggregation caches, and model references.

        Args:
            cfg: Configuration arguments containing hyperparameters.
            global_data: Dictionary with global dataset references.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super().__init__(cfg, global_data, data_dir, message_pool, device)

        self.feat_data = self.task.data.x.to(self.device)
        self.num_feats = self.feat_data.shape[1]
        self.v_dim = getattr(self.task.data, "v_dim", None)
        self.t_dim = getattr(self.task.data, "t_dim", None)
        self.max_edges_per_node = getattr(cfg, "fedgm_max_edges_per_node", 64)

        self.pge = PGE(nfeat=self.num_feats, nnodes=0, device=self.device, args=cfg).to(self.device)

        self.round: int = 0
        self.best_loss: float = float('inf')
        self.best_syn_x: Optional[torch.Tensor] = None
        self.syn_x: Optional[nn.Parameter] = None
        self.syn_y: Optional[torch.Tensor] = None
        self.adj_syn: Optional[torch.Tensor] = None
        self.all_syn_class_indices: Dict[int, Dict[int, List[int]]] = {}
        self.global_class_gradient: Dict[int, List[torch.Tensor]] = {}
        self.c_sum: Dict[int, int] = {}

        self.optimizer_feat: Optional[torch.optim.Adam] = None

    def send_message(self):
        """Broadcasts current global model parameters to all clients."""
        self.message_pool["server"] = {
            "weight": list(self.task.model.parameters())
        }

    def _init_global_synthetic_graph(self, client_updates: List[Dict]):
        """Assembles the global synthetic graph from client synthetic graphs.

        Concatenates synthetic features and labels from all clients, adjusts
        per-client class indices with global offsets, and initializes the
        PGE adjacency and feature optimizer.

        Args:
            client_updates: List of client message dicts, each containing
                'syn_x', 'syn_y', 'local_syn_class_indices', 'num_syn_nodes',
                and 'client_id'.
        """
        x_list: List[torch.Tensor] = []
        y_list: List[torch.Tensor] = []
        self.all_syn_class_indices = {}
        num_tot_nodes = 0

        for upd in client_updates:
            client_id = upd["client_id"]
            x_list.append(upd["syn_x"])
            y_list.append(upd["syn_y"])
            syn_class_indices = upd["local_syn_class_indices"]
            adjusted_indices = {}
            for c, ind in syn_class_indices.items():
                adjusted_indices[c] = [ind[0] + num_tot_nodes, ind[1] + num_tot_nodes]
            self.all_syn_class_indices[client_id] = adjusted_indices
            num_tot_nodes += upd["num_syn_nodes"]

        self.syn_x = nn.Parameter(torch.cat(x_list, dim=0).to(self.device))
        self.syn_y = torch.cat(y_list, dim=0).to(self.device)
        self.pge.nnodes = num_tot_nodes
        self.adj_syn = self.pge(self.syn_x)
        lr_feat = getattr(self.args, "fedgm_lr_feat", 1e-2)
        self.optimizer_feat = torch.optim.Adam([self.syn_x], lr=lr_feat)

    def _aggregate_gradient(self, client_updates: List[Dict]):
        """Aggregates per-class gradients from clients using class-count weighting.

        For each class, computes a weighted average of client gradients where
        each client's weight is proportional to its number of training nodes
        for that class.

        Args:
            client_updates: List of client message dicts, each containing
                'local_class_gradient', 'local_num_class_dict', and 'client_id'.
        """
        self.global_class_gradient = {}
        self.c_sum = {c: 0 for c in range(self.task.num_global_classes)}
        all_local_num_class: Dict[int, Dict[int, int]] = {}
        all_local_gradient: Dict[int, Dict[int, List[torch.Tensor]]] = {}

        for upd in client_updates:
            client_id = upd["client_id"]
            all_local_gradient[client_id] = upd["local_class_gradient"]
            all_local_num_class[client_id] = upd["local_num_class_dict"]
            for c, cnt in all_local_num_class[client_id].items():
                self.c_sum[c] += cnt

        for c in range(self.task.num_global_classes):
            if self.c_sum[c] == 0:
                continue
            aggregated_grad: List[torch.Tensor] = []
            for upd in client_updates:
                client_id = upd["client_id"]
                local_gradient = all_local_gradient[client_id].get(c, [])
                if not local_gradient:
                    continue
                local_cnt = all_local_num_class[client_id].get(c, 1)
                weight = local_cnt / self.c_sum[c]
                if not aggregated_grad:
                    aggregated_grad = [g * weight for g in local_gradient]
                else:
                    aggregated_grad = [agg + g * weight for agg, g in zip(aggregated_grad, local_gradient)]
            self.global_class_gradient[c] = aggregated_grad

    def gradient_match(self):
        """Performs global gradient matching to refine the synthetic graph.

        For each class, computes synthetic gradients via a forward pass on the
        per-client synthetic subgraphs (block-diagonal structure), then matches
        them against the aggregated real gradients. Includes adjacency
        regularization. Updates synthetic features and tracks the best loss.
        """
        syn_x, syn_y = self.syn_x, self.syn_y
        # recompute adj each round to avoid reusing old graph
        adj_syn = self.pge(syn_x)
        total_loss = torch.tensor(0.0, device=self.device)
        dis_metric = getattr(self.args, "fedgm_dis_metric", "mse")
        reg_weight = getattr(self.args, "fedgm_reg_weight", 1e-3)
        local_loss_ratio = getattr(self.args, "fedgm_local_loss_ratio", 0.7)

        for c in range(self.task.num_global_classes):
            if self.c_sum[c] == 0 or c not in self.global_class_gradient:
                continue
            syn_x_c_list: List[torch.Tensor] = []
            syn_y_c_list: List[torch.Tensor] = []
            adj_syn_c_list: List[torch.Tensor] = []

            for client_id, syn_indices in self.all_syn_class_indices.items():
                if c not in syn_indices:
                    continue
                ind = syn_indices[c]
                syn_x_c_list.append(syn_x[ind[0]:ind[1]])
                syn_y_c_list.append(syn_y[ind[0]:ind[1]])
                adj_syn_c_list.append(adj_syn[ind[0]:ind[1], ind[0]:ind[1]])

            if not syn_x_c_list:
                continue

            syn_x_c = torch.cat(syn_x_c_list, dim=0)
            syn_y_c = torch.cat(syn_y_c_list, dim=0)
            adj_syn_c = torch.block_diag(*adj_syn_c_list).to(self.device)

            pred_syn = model_forward_logits_with_adj(
                self.task.model,
                syn_x_c,
                adj_syn_c,
                v_dim=self.v_dim,
                t_dim=self.t_dim,
                max_edges_per_node=self.max_edges_per_node,
            )
            loss_syn = F.nll_loss(pred_syn, syn_y_c)
            grad_syn = torch.autograd.grad(loss_syn, self.task.model.parameters(), create_graph=True, allow_unused=True)
            grad_syn = [g if g is not None else torch.zeros_like(p) for g, p in zip(grad_syn, self.task.model.parameters())]

            loss_match = match_loss(
                grad_syn, self.global_class_gradient[c],
                dis_metric=dis_metric,
                device=self.device
            ) * local_loss_ratio
            loss_reg = regularization(
                adj_syn_c, syn_y_c,
                reg_type="combo",
                device=self.device
            ) * reg_weight

            coeff = self.c_sum[c] / max(self.c_sum.values())
            total_loss += coeff * (loss_match + loss_reg)

        self.optimizer_feat.zero_grad()
        total_loss.backward()
        self.optimizer_feat.step()

        if total_loss.item() < self.best_loss:
            self.best_loss = total_loss.item()
            self.best_syn_x = copy.deepcopy(syn_x)
        # keep latest adj for downstream training
        self.adj_syn = adj_syn.detach()

    def _train_on_synthetic(self, iters: int = 200):
        """Trains the global model on the synthetic graph.

        Uses the current synthetic features and adjacency to train the global
        GNN model with NLL loss for a specified number of iterations.

        Args:
            iters: Number of training iterations on the synthetic graph.
        """
        # simple training loop on synthetic graph for global model
        opt = self.task.optim if hasattr(self.task, 'optim') and self.task.optim is not None else torch.optim.Adam(self.task.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        loss_fn = nn.NLLLoss()
        for _ in range(iters):
            opt.zero_grad()
            logp = model_forward_logits_with_adj(
                self.task.model,
                self.syn_x,
                self.adj_syn,
                v_dim=self.v_dim,
                t_dim=self.t_dim,
                max_edges_per_node=self.max_edges_per_node,
            )
            loss = loss_fn(logp, self.syn_y)
            loss.backward()
            opt.step()

    def execute(self):
        """Executes one round of the FedGM server-side procedure.

        At round 0: assembles the global synthetic graph from client submissions.
        At subsequent rounds: aggregates client gradients and performs gradient
        matching to refine the synthetic graph.
        Finally, trains the global model on the synthetic graph.
        """
        round_id = self.message_pool.get("round", 0)
        sampled = self.message_pool.get("sampled_clients", list(range(self.args.num_clients)))
        client_updates = [self.message_pool.get(f"client_{cid}") for cid in sampled]

        if round_id == 0:
            self._init_global_synthetic_graph(client_updates)
        else:
            self._aggregate_gradient(client_updates)
            self.gradient_match()

        # train global model on current synthetic graph
        train_iters = getattr(self.args, "fedgm_server_train_iters", 100)
        self._train_on_synthetic(train_iters)

    # use default task.evaluate; no override needed
