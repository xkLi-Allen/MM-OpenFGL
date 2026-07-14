import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict
from mm_openfgl.flcore.fedgc.gib_gcn import GibGCN
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedgm.model import model_forward_logits_with_adj
from mm_openfgl.flcore.fedgm.utils import match_loss, regularization


class PGE(torch.nn.Module):
    """Parameterized Graph Estimator (PGE) for learning a synthetic adjacency matrix.

    Maps node features to an adjacency matrix via a learned linear projection
    followed by a sigmoid activation, producing a dense symmetric adjacency
    with zeroed diagonal.
    """
    def __init__(self, nfeat, nnodes, device, **kwargs):
        """Initializes the PGE module.

        Args:
            nfeat: Dimensionality of input node features.
            nnodes: Number of nodes in the synthetic graph.
            device: Torch device for computation.
            **kwargs: Additional keyword arguments (unused).
        """
        super().__init__()
        self.fc = torch.nn.Linear(nfeat, nnodes)
        self.device = device

    def forward(self, x):
        """Generates a synthetic adjacency matrix from node features.

        Args:
            x: Node feature matrix of shape (nnodes, nfeat).

        Returns:
            torch.Tensor: Symmetric adjacency matrix of shape (nnodes, nnodes)
                with zero diagonal.
        """
        adj = torch.sigmoid(torch.mm(self.fc(x), self.fc(x).t()))
        # avoid in-place ops that break autograd; zero diagonal with masking
        mask = 1 - torch.eye(adj.size(0), device=adj.device)
        adj = adj * mask
        return adj


class FedGCServer(BaseServer):
    """Server for the FedGC (Federated Graph Condensation) algorithm.

    Aggregates per-class gradients from clients and performs gradient matching
    to learn a compact synthetic graph (features + adjacency via PGE). The
    global model is then trained on this synthetic graph and broadcast to
    clients for the next round.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        """Initializes the FedGC server.

        Sets up the global GNN backbone, synthetic graph components (features,
        labels, PGE adjacency generator), and optimizers for gradient matching.

        Args:
            args: Configuration arguments containing hyperparameters.
            global_data: Dictionary with global dataset references.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super().__init__(args, global_data, data_dir, message_pool, device)
        self._apply_fedgc_defaults()
        self.class_num = self.task.num_global_classes

        # Global backbone
        self.task.load_custom_model(GibGCN(
            nfeat=self.task.num_feats,
            nhid=getattr(self.args, "hid_dim", 64),
            nclass=self.class_num,
            nlayers=getattr(self.args, "num_layers", 2),
            dropout=getattr(self.args, "dropout", 0.5),
            device=self.device,
        ).to(self.device))

        # Synthetic graph settings
        self.reduction_rate = float(getattr(self.args, "fedgc_reduction_rate", 0.84))
        self.lr_feat = float(getattr(self.args, "fedgc_lr_feat", 1e-2))
        self.lr_adj = float(getattr(self.args, "fedgc_lr_adj", 1e-2))
        self.alpha = float(getattr(self.args, "fedgc_alpha", 0.0))

        # Build synthetic labels and features
        train_mask = self.task.processed_data["train_mask"]
        train_labels = self.task.processed_data["data"].y[train_mask].detach().cpu()
        self.labels_syn, self.syn_class_indices, self.num_class_dict = self._generate_labels_syn(train_labels)

        num_syn = len(self.labels_syn)
        feat_dim = self.task.num_feats
        init_feat = torch.randn(num_syn, feat_dim) * 0.01
        self.syn_x = nn.Parameter(init_feat.to(self.device))
        self.syn_y = torch.LongTensor(self.labels_syn).to(self.device)

        self.pge = PGE(nfeat=feat_dim, nnodes=num_syn, device=self.device, args=self.args).to(self.device)
        self.optimizer_feat = torch.optim.Adam([self.syn_x], lr=self.lr_feat)
        self.optimizer_pge = torch.optim.Adam(self.pge.parameters(), lr=self.lr_adj)

        # Bookkeeping for aggregation
        self.class_totals = defaultdict(int)
        self.agg_grad_by_class = {}

    def _generate_labels_syn(self, train_labels: torch.Tensor):
        """Generate synthetic labels with per-class quotas and indices."""
        # count per-class
        counts = defaultdict(int)
        for lab in train_labels.tolist():
            counts[int(lab)] += 1

        labels_syn = []
        syn_class_indices = {}
        num_class_dict = {}
        n = int(train_labels.numel())
        allocated = 0
        # sort by count ascending to ensure at least one per class
        for ix, (c, num) in enumerate(sorted(counts.items(), key=lambda x: x[1])):
            if ix == len(counts) - 1:
                num_c = max(int(n * self.reduction_rate) - allocated, 1)
            else:
                num_c = max(int(num * self.reduction_rate), 1)
            start = len(labels_syn)
            labels_syn += [c] * num_c
            syn_class_indices[c] = [start, start + num_c]
            num_class_dict[c] = num_c
            allocated += num_c
        return labels_syn, syn_class_indices, num_class_dict

    def send_message(self):
        """Broadcasts current global model parameters to all clients."""
        self.message_pool["server"] = {"weight": list(self.task.model.parameters())}

    def _aggregate_client_gradients(self):
        """Aggregate per-class gradients from sampled clients with class-count weights."""
        sampled = self.message_pool.get("sampled_clients", list(range(self.args.num_clients)))
        client_msgs = [self.message_pool.get(f"client_{cid}") for cid in sampled]

        self.class_totals = defaultdict(int)
        agg_grad_by_class = {}

        for msg in client_msgs:
            if msg is None:
                continue
            for c, cnt in msg.get("class_counts", {}).items():
                self.class_totals[c] += cnt

        for c in range(self.class_num):
            if self.class_totals.get(c, 0) == 0:
                continue
            weighted = None
            for msg in client_msgs:
                if msg is None:
                    continue
                if c not in msg.get("gradient", {}):
                    continue
                cls_count = msg.get("class_counts", {}).get(c, 0)
                if cls_count == 0:
                    continue
                weight = cls_count / self.class_totals[c]
                grads = msg["gradient"][c]
                if weighted is None:
                    weighted = [g * weight for g in grads]
                else:
                    weighted = [ag + g * weight for ag, g in zip(weighted, grads)]
            if weighted is not None:
                agg_grad_by_class[c] = weighted

        self.agg_grad_by_class = agg_grad_by_class

    def _gradient_match_step(self):
        """Perform one gradient matching step to update synthetic graph (feat/adj)."""
        syn_x, syn_y = self.syn_x, self.syn_y
        adj_syn = self.pge(syn_x)

        # BN-safe training: rely on model forward helper to get log-probs
        total_loss = torch.tensor(0.0, device=self.device)

        for c in range(self.class_num):
            if c not in self.agg_grad_by_class or self.class_totals.get(c, 0) == 0:
                continue

            ind = self.syn_class_indices.get(c, None)
            if ind is None or ind[1] - ind[0] == 0:
                continue

            syn_x_c = syn_x[ind[0]: ind[1]]
            syn_y_c = syn_y[ind[0]: ind[1]]
            adj_syn_c = adj_syn[ind[0]: ind[1], ind[0]: ind[1]]

            logits_syn = model_forward_logits_with_adj(
                self.task.model, syn_x_c, adj_syn_c
            )
            loss_syn = F.nll_loss(logits_syn, syn_y_c)
            grad_syn = torch.autograd.grad(
                loss_syn, self.task.model.parameters(), create_graph=True, allow_unused=True
            )
            grad_syn = [g if g is not None else torch.zeros_like(p) for g, p in zip(grad_syn, self.task.model.parameters())]

            # match loss with aggregated real gradients
            coeff = self.num_class_dict[c] / max(self.num_class_dict.values())
            loss_match = match_loss(grad_syn, self.agg_grad_by_class[c], dis_metric="mse", device=self.device)
            loss_reg = self.alpha * regularization(adj_syn_c, syn_y_c, reg_type="combo", device=self.device)
            total_loss += coeff * (loss_match + loss_reg)

        # alternate update feat and adj as in original flow
        self.optimizer_feat.zero_grad()
        self.optimizer_pge.zero_grad()
        total_loss.backward()
        # simple schedule: update adj for early phase, else feat
        round_id = int(self.message_pool.get("round", 0))
        if round_id % 50 < 10:
            self.optimizer_pge.step()
        else:
            self.optimizer_feat.step()

        # cache latest adj for downstream training
        self.adj_syn = adj_syn.detach()

    def _train_global_on_synthetic(self, iters: int = 100):
        """Trains the global model on the synthetic graph.

        Uses the current synthetic features and adjacency to train the global
        GNN model with NLL loss for a specified number of iterations.

        Args:
            iters: Number of training iterations on the synthetic graph.
        """
        opt = self.task.optim if hasattr(self.task, 'optim') and self.task.optim is not None else torch.optim.Adam(self.task.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        loss_fn = nn.NLLLoss()
        for _ in range(iters):
            opt.zero_grad()
            logp = model_forward_logits_with_adj(self.task.model, self.syn_x, self.adj_syn)
            loss = loss_fn(logp, self.syn_y)
            loss.backward()
            opt.step()

    def execute(self):
        """Executes one round of the FedGC server-side procedure.

        Steps:
            1. Aggregate per-class gradients from sampled clients.
            2. Perform gradient matching to update synthetic graph features/adjacency.
            3. Train global model on the updated synthetic graph.
        """
        # 1) aggregate client gradients
        self._aggregate_client_gradients()
        if not self.agg_grad_by_class:
            return
        # 2) gradient matching to update synthetic graph
        self._gradient_match_step()
        # 3) train global model on synthetic graph for a few iters
        train_iters = int(getattr(self.args, "fedgc_server_train_iters", 100))
        self._train_global_on_synthetic(train_iters)

    def _apply_fedgc_defaults(self):
        """Fill missing FedGC server-side hyperparameters."""
        defaults = {
            "fedgc_reduction_rate": 1.0,
            "fedgc_lr_feat": 5e-3,
            "fedgc_lr_adj": 5e-3,
            "fedgc_alpha": 1e-3,
            "fedgc_server_train_iters": 150,
        }
        for key, val in defaults.items():
            if not hasattr(self.args, key) or getattr(self.args, key) is None:
                setattr(self.args, key, val)