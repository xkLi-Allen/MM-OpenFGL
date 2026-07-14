import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedhero._utils import resolve_config, build_similarity, topk_adj, dense_adj_from_edge_index, graph_loss


class StructureLearner(nn.Module):
    def __init__(self, in_dim, proj_dim, dropout):
        super().__init__()
        if proj_dim is None or proj_dim <= 0:
            proj_dim = in_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x):
        return self.net(x)


class FedHEROClient(BaseClient):
    """
    FedHEROClient is a client implementation for the Federated Graph Learning framework
    inspired by FedHERO. The client maintains a local classifier while sharing a
    structure-learner across clients to build latent kNN graphs and regularize
    training with graph smoothness and sparsity.
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedHEROClient, self).__init__(args, client_id, data, data_dir, message_pool, device, personalized=True)
        self.cfg = resolve_config(args)
        self.structure_learner = StructureLearner(
            in_dim=getattr(args, "hid_dim", self.task.model.hid_dim if hasattr(self.task.model, "hid_dim") else 64),
            proj_dim=self.cfg["proj_dim"],
            dropout=self.cfg["dropout"],
        ).to(self.device)

    def _sync_structure_learner(self):
        if "server" not in self.message_pool:
            return
        if "structure_learner" not in self.message_pool["server"]:
            return
        with torch.no_grad():
            for ((_, local_param), (_, global_param)) in zip(
                self.structure_learner.named_parameters(),
                self.message_pool["server"]["structure_learner"],
            ):
                local_param.data.copy_(global_param)

    def _build_graph_loss(self, data, embedding):
        num_nodes = embedding.shape[0]
        if num_nodes > self.cfg["max_nodes_for_dense"]:
            return embedding.new_tensor(0.0)

        z = self.structure_learner(embedding)
        sim = build_similarity(z, sim_metric=self.cfg["sim_metric"])
        sim.fill_diagonal_(0)
        A_hat = topk_adj(sim, self.cfg["topk"])

        if self.cfg["graph_skip"] > 0:
            A_orig = dense_adj_from_edge_index(data.edge_index, num_nodes, device=embedding.device)
            A_hat = (1 - self.cfg["graph_skip"]) * A_hat + self.cfg["graph_skip"] * A_orig

        return graph_loss(A_hat, embedding, self.cfg["smooth"], self.cfg["sparse"])

    def execute(self):
        self._sync_structure_learner()
        if self.args.task != "node_cls":
            self.task.train()
            return
        self.task.model.train()
        self.structure_learner.train()

        data = self.task.processed_data["data"]
        train_mask = self.task.processed_data["train_mask"]

        lr = getattr(self.args, "lr", 1e-3)
        weight_decay = getattr(self.args, "weight_decay", 0.0)
        optimizer = torch.optim.Adam(
            list(self.task.model.parameters()) + list(self.structure_learner.parameters()),
            lr=lr,
            weight_decay=weight_decay,
        )

        for _ in range(self.args.num_epochs):
            optimizer.zero_grad()
            logits, embedding, _, _ = self.task._forward(data)
            loss = self.task.loss_fn(embedding, logits, data.y, train_mask)
            reg = self._build_graph_loss(data, embedding)
            loss = loss + reg
            loss.backward()
            optimizer.step()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "structure_learner": list(self.structure_learner.named_parameters()),
        }
