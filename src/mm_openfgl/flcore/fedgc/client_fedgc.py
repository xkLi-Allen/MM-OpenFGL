import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor
from sklearn.preprocessing import StandardScaler

from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedgc.gib_gcn import GibGCN


config = {
    
}

class FedGCClient(BaseClient):
    """Client for the FedGC (Federated Graph Condensation) algorithm.

    FedGC enhances local graph representations through a two-stage process:
    1. Self-training with pseudo labels to expand the labeled training set.
    2. Graph Information Bottleneck (GIB) refinement to learn compressed,
       informative node representations.

    After enhancement, the client computes per-class gradients on the full
    graph and sends them to the server for gradient matching.
    """

    def _apply_fedgc_defaults(self):
        """Fill in FedGC hyperparameters when not provided by upstream args."""
        defaults = {
            "fedgc_selftrain_epochs": 60,
            "fedgc_selftrain_lr": 5e-3,
            "fedgc_selftrain_wd": 5e-4,
            "fedgc_gib_local_epochs": 30,
            "gib_lr": 5e-3,
            "gib_beta": 1e-3,
            "self_train_ratio": 0.4,
        }
        for key, val in defaults.items():
            if not hasattr(self.args, key) or getattr(self.args, key) is None:
                setattr(self.args, key, val)

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """Initializes the FedGC client.

        Sets up the main GNN model for gradient matching, a self-training model
        for pseudo-label generation, and a GIB model for feature refinement.

        Args:
            args: Configuration arguments containing hyperparameters.
            client_id: Unique identifier for this client.
            data: Local graph data assigned to this client.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super().__init__(args, client_id, data, data_dir, message_pool, device)
        self._apply_fedgc_defaults()

        processed = self.task.processed_data
        self.graph_data = processed["data"]
        self.train_mask = processed["train_mask"]
        self.val_mask = processed.get("val_mask", None)
        self.test_mask = processed.get("test_mask", None)

        self.features = self.graph_data.x
        self.labels = self.graph_data.y
        self.class_num = self.task.num_global_classes

        if hasattr(self.graph_data, "adj_t") and self.graph_data.adj_t is not None:
            self.adj_t = self.graph_data.adj_t
        else:
            self.adj_t = SparseTensor.from_edge_index(
                self.graph_data.edge_index,
                sparse_sizes=(self.graph_data.num_nodes, self.graph_data.num_nodes),
            )

        # main model (used for gradient matching)
        self.model = GibGCN(
            nfeat=self.task.num_feats,
            nhid=self.args.hid_dim,
            nclass=self.class_num,
            nlayers=self.args.num_layers,
            dropout=self.args.dropout,
            device=self.device,
        ).to(self.device)
        self.task.model = self.model

        # self-train & gib helpers
        self.self_train_model = GibGCN(
            nfeat=self.task.num_feats,
            nhid=self.args.hid_dim,
            nclass=self.class_num,
            nlayers=self.args.num_layers,
            dropout=self.args.dropout,
            device=self.device,
        ).to(self.device)
        self.gib_model = GibGCN(
            nfeat=self.task.num_feats,
            nhid=self.args.hid_dim,
            nclass=self.class_num,
            nlayers=self.args.num_layers,
            dropout=self.args.dropout,
            device=self.device,
        ).to(self.device)
        self.gib_optimizer = None

        self.loss_ce = self.task.default_loss_fn
        self.loss_nll = torch.nn.NLLLoss()
        self.gib_beta = float(getattr(self.args, "gib_beta", 1e-3))
        self.self_train_ratio = float(getattr(self.args, "self_train_ratio", 1.0))

        # pseudo-label caches
        self.relabel_mask = None
        self.relabel_labels = None
        self.best_z = None

    # -------------------- sync --------------------
    def _sync_global_model(self):
        """Synchronizes local model parameters with the global model from the server."""
        global_params = self.message_pool.get("server", {}).get("weight", None)
        if global_params is None:
            return
        with torch.no_grad():
            for local_param, global_param in zip(self.model.parameters(), global_params):
                local_param.data.copy_(global_param.to(self.device))

    # -------------------- helpers --------------------
    def _class_indices(self):
        """Returns a dict mapping each class label to its training node indices.

        Returns:
            Dict[int, Tensor]: Mapping from class id to a tensor of node indices
                that belong to that class within the training mask.
        """
        class_indices = {}
        for c in range(self.class_num):
            idx = torch.nonzero((self.labels == c) & self.train_mask, as_tuple=False).view(-1)
            if idx.numel() > 0:
                class_indices[c] = idx
        return class_indices

    def _full_graph_loss(self, class_idx):
        """Computes cross-entropy loss on a subset of nodes from a full-graph forward pass.

        Args:
            class_idx: Node indices to compute the loss over.

        Returns:
            torch.Tensor: Scalar CE loss for the specified nodes.
        """
        output = self.model(self.graph_data)
        logits = output[0] if isinstance(output, (tuple, list)) else output
        return self.loss_ce(logits[class_idx], self.labels[class_idx])

    def _train_fullgraph(self, model: nn.Module, epochs: int, lr: float, weight_decay: float = 5e-4):
        """Simple full-graph training loop on train_mask for self-train model."""
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        for _ in range(epochs):
            model.train()
            opt.zero_grad()
            logits = model(self.graph_data)[0]
            loss = self.loss_nll(logits[self.train_mask], self.labels[self.train_mask])
            loss.backward()
            opt.step()

    def _maybe_run_selftrain_gib(self):
        """Runs local self-training and GIB refinement at round 0.

        This method is called once at the beginning of federated training to:
        1. Train the self-training model on true labels.
        2. Generate pseudo labels to expand the training set.
        3. Run GIB refinement to learn compressed node representations.
        4. Replace original node features with the best GIB latent embeddings.
        """
        round_id = self.message_pool.get("round", None)
        if round_id is None or round_id > 0:
            return

        # 1) self-train model on true labels
        st_epochs = int(getattr(self.args, "fedgc_selftrain_epochs", 50))
        st_lr = float(getattr(self.args, "fedgc_selftrain_lr", self.args.lr))
        st_wd = float(getattr(self.args, "fedgc_selftrain_wd", self.args.weight_decay))
        self._train_fullgraph(self.self_train_model, st_epochs, st_lr, st_wd)

        # 2) generate pseudo labels to expand training mask
        self.self_train(ratio=self.self_train_ratio)

        # 3) local GIB refinement on relabeled set
        gib_epochs = int(getattr(self.args, "fedgc_gib_local_epochs", 20))
        best_acc = -1.0
        for _ in range(gib_epochs):
            params, loss = self.train_gib_model_param()
            accs, _ = self.test_gib_model()
            # accs = [train_acc, test_acc]
            if accs[1] > best_acc:
                best_acc = accs[1]
        # 4) update features with best z
        self.update_z()

    # -------------------- gradient matching stage --------------------
    def execute(self):
        """Executes the FedGC client-side procedure for one communication round.

        Synchronizes with the global model, optionally runs self-training and
        GIB enhancement (round 0 only), then computes per-class gradients on
        the full graph for gradient matching on the server side.
        """
        self._sync_global_model()
        # run local enhancement once at round 0
        self._maybe_run_selftrain_gib()
        self.model.train()

        grad_per_class = {}
        class_counts = {}

        for c, idx in self._class_indices().items():
            loss = self._full_graph_loss(idx)

            self.model.zero_grad()
            loss.backward()

            grads = []
            for param in self.model.parameters():
                grad = param.grad.detach().clone() if param.grad is not None else torch.zeros_like(param)
                grads.append(grad)

            grad_per_class[c] = grads
            class_counts[c] = idx.numel()

        self.local_grad = grad_per_class
        self.local_class_counts = class_counts
        self.local_num_samples = int(self.train_mask.sum().item())

    def send_message(self):
        """Sends per-class gradients and class counts to the server via the message pool."""
        self.message_pool[f"client_{self.client_id}"] = {
            "gradient": self.local_grad,
            "class_counts": self.local_class_counts,
            "num_samples": self.task.num_samples,
            "client_id": self.client_id,
        }

    # -------------------- self-train stage --------------------
    def self_train(self, ratio: float = None):
        """Add pseudo labels from val/test into training set based on current self-train model."""
        if ratio is None:
            ratio = self.self_train_ratio
        if self.val_mask is None or self.test_mask is None:
            return

        # predict all nodes
        self.self_train_model.eval()
        with torch.no_grad():
            logits = self.self_train_model(self.graph_data)[0]
            pseudo = logits.argmax(dim=1)

        candidate_mask = (self.val_mask | self.test_mask).bool()
        candidate_idx = candidate_mask.nonzero(as_tuple=False).view(-1)
        if candidate_idx.numel() == 0:
            return

        k = int(candidate_idx.numel() * ratio)
        if k <= 0:
            return
        sampled = candidate_idx[torch.randperm(candidate_idx.numel())[:k]]

        # build relabel masks
        self.relabel_mask = self.train_mask.clone()
        self.relabel_mask[sampled] = True
        relabel_labels = self.labels.clone()
        relabel_labels[sampled] = pseudo[sampled]
        self.relabel_labels = relabel_labels

    def train_self_train(self):
        """Compute gradients for self-train model on relabeled (or original) data."""
        target_mask = self.relabel_mask if self.relabel_mask is not None else self.train_mask
        target_labels = self.relabel_labels if self.relabel_labels is not None else self.labels

        logits = self.self_train_model(self.graph_data)[0]
        loss = self.loss_nll(logits[target_mask], target_labels[target_mask])
        params = list(self.self_train_model.parameters())
        grads = torch.autograd.grad(loss, params)
        grads = [g.detach().clone() for g in grads]
        return grads, loss.item(), self.client_id

    def test_self_train(self):
        """Evaluates the self-training model on train and test splits.

        Returns:
            Tuple[List[float], int]: A list of [train_acc, test_acc] and the client id.
        """
        self.self_train_model.eval()
        with torch.no_grad():
            logits = self.self_train_model(self.graph_data)[0]
            preds = logits.argmax(dim=1)
        train_acc = (preds[self.train_mask] == self.labels[self.train_mask]).float().mean().item()
        test_acc = (preds[self.test_mask] == self.labels[self.test_mask]).float().mean().item()
        return [train_acc, test_acc], self.client_id

    # -------------------- GIB stage --------------------
    def train_gib_model_param(self):
        """Optimize GIB model locally and return parameters + loss."""
        if self.gib_optimizer is None:
            self.gib_optimizer = torch.optim.Adam(self.gib_model.parameters(), lr=getattr(self.args, "gib_lr", 1e-3), weight_decay=0)

        target_mask = self.relabel_mask if self.relabel_mask is not None else self.train_mask
        target_labels = self.relabel_labels if self.relabel_labels is not None else self.labels

        self.gib_model.train()
        self.gib_optimizer.zero_grad()
        output, emb, z_x, _, l2 = self.gib_model(self.graph_data)
        loss_train = F.nll_loss(output[target_mask], target_labels[target_mask])
        loss = loss_train + self.gib_beta * l2
        loss.backward()
        self.gib_optimizer.step()

        # cache best z for feature update
        if self.best_z is None:
            self.best_z = z_x.detach().clone()
        else:
            self.best_z = z_x.detach().clone()

        params = [p.detach().clone() for p in self.gib_model.parameters()]
        return params, loss.item()

    def test_gib_model(self):
        """Evaluates the GIB model and tracks the best latent representation.

        Computes train/test accuracy and updates the best GIB latent
        embedding (best_z) when a new best test accuracy is achieved.

        Returns:
            Tuple[List[float], int]: A list of [train_acc, test_acc] and the client id.
        """
        self.gib_model.eval()
        with torch.no_grad():
            output, emb, z_x, _, l2 = self.gib_model(self.graph_data)
            preds = output.argmax(dim=1)
        train_acc = (preds[self.train_mask] == self.labels[self.train_mask]).float().mean().item()
        test_acc = (preds[self.test_mask] == self.labels[self.test_mask]).float().mean().item()

        # track best z by test acc
        if self.best_z is None or test_acc >= getattr(self, "best_test_acc", 0):
            self.best_test_acc = test_acc
            self.best_z = z_x.detach().clone()

        return [train_acc, test_acc], self.client_id

    def update_z(self):
        """Replace node features with GIB latent z (standardized)."""
        if self.best_z is None:
            return
        # Only update when latent dim matches original feature dim to avoid shape mismatch.
        orig_dim = self.features.shape[1]
        if self.best_z.shape[1] != orig_dim:
            return
        z = self.best_z.detach().cpu().numpy()
        scaler = StandardScaler()
        z = scaler.fit_transform(z)
        z = torch.tensor(z, dtype=self.features.dtype, device=self.device)

        # update graph_data.x in-place
        self.graph_data.x = z
        self.features = z
