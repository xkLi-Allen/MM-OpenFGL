import torch
from torch.optim import Adam
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedgls.fedgls_config import config
from mm_openfgl.flcore.fedgls._utils import (
    get_graphless_clients,
    set_requires_grad,
    FeatureEncoder,
    GraphLearner,
    contrastive_loss,
    kd_kl_divergence,
)


class FedGLSClient(BaseClient):
    """
    FedGLS client implementation for graphless federated graph learning.

    This client maintains:
    - a GNN model (task model)
    - a feature encoder (MLP)
    - a graph learner (for graphless clients only)
    """

    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(FedGLSClient, self).__init__(args, client_id, data, data_dir, message_pool, device, personalized=False)

        self.graphless_clients = get_graphless_clients(args, message_pool, config)
        self.is_graphless = self.client_id in self.graphless_clients

        encoder_hidden_dim = config.get("encoder_hidden_dim", self.args.hid_dim)
        encoder_num_layers = config.get("encoder_num_layers", 2)
        encoder_dropout = config.get("encoder_dropout", self.args.dropout)

        graph_hidden_dim = config.get("graph_hidden_dim", self.args.hid_dim)
        graph_out_dim = config.get("graph_out_dim", self.args.hid_dim)
        graph_num_layers = config.get("graph_num_layers", 2)
        graph_dropout = config.get("graph_dropout", self.args.dropout)

        self.feature_encoder = FeatureEncoder(
            input_dim=self.task.num_feats,
            hidden_dim=encoder_hidden_dim,
            output_dim=self.args.hid_dim,
            num_layers=encoder_num_layers,
            dropout=encoder_dropout,
        ).to(self.device)

        self.graph_learner = GraphLearner(
            input_dim=self.task.num_feats,
            hidden_dim=graph_hidden_dim,
            output_dim=graph_out_dim,
            num_layers=graph_num_layers,
            dropout=graph_dropout,
            k=config.get("knn_k", 8),
            symmetric=config.get("symmetric", True),
            self_loop=config.get("self_loop", False),
        ).to(self.device)

        self.encoder_optimizer = Adam(
            self.feature_encoder.parameters(),
            lr=config.get("lr_encoder", self.args.lr),
            weight_decay=self.args.weight_decay,
        )
        self.graph_optimizer = Adam(
            self.graph_learner.parameters(),
            lr=config.get("lr_graph", self.args.lr),
            weight_decay=self.args.weight_decay,
        )

    def _build_data_with_graph(self, edge_index, edge_weight):
        data = self.task.data
        if edge_index is None:
            return data
        new_data = data.clone()
        new_data.edge_index = edge_index
        if edge_weight is not None:
            new_data.edge_weight = edge_weight
        return new_data

    def _update_graph_learner(self, data):
        set_requires_grad(self.task.model, False)
        set_requires_grad(self.feature_encoder, False)
        set_requires_grad(self.graph_learner, True)

        self.graph_learner.train()
        self.graph_optimizer.zero_grad()

        _, _, rep = self.graph_learner(data.x, return_rep=True)
        h = self.feature_encoder(data.x)

        cl_loss = contrastive_loss(rep, h, temperature=config.get("cl_temperature", 0.2))
        cl_loss.backward()
        self.graph_optimizer.step()

    def _update_gnn(self, data):
        set_requires_grad(self.task.model, True)
        set_requires_grad(self.feature_encoder, False)
        set_requires_grad(self.graph_learner, False)

        self.task.model.train()
        self.task.optim.zero_grad()

        logits, _, _, _ = self.task.model(data)
        ce_loss = self.task.default_loss_fn(logits[self.task.train_mask], data.y[self.task.train_mask])
        ce_loss.backward()
        self.task.optim.step()

    def _update_feature_encoder(self, data):
        set_requires_grad(self.task.model, False)
        set_requires_grad(self.feature_encoder, True)
        set_requires_grad(self.graph_learner, False)

        self.feature_encoder.train()
        self.encoder_optimizer.zero_grad()

        self.task.model.eval()
        with torch.no_grad():
            logits_teacher, _, _, _ = self.task.model(data)

        h = self.feature_encoder(data.x)
        logits_student = self.task.model.classifier(h)

        kd_loss = kd_kl_divergence(
            logits_teacher,
            logits_student,
            temperature=config.get("kd_temperature", 1.0),
        )

        total_loss = config.get("lambda_kd", 1.0) * kd_loss
        total_loss.backward()
        self.encoder_optimizer.step()

    def _local_train(self):
        for _ in range(self.args.num_epochs):
            if self.is_graphless:
                edge_index, edge_weight = self.graph_learner(self.task.data.x)
                data = self._build_data_with_graph(edge_index, edge_weight)
                self._update_graph_learner(data)

                edge_index, edge_weight = self.graph_learner(self.task.data.x)
                data = self._build_data_with_graph(edge_index, edge_weight)
            else:
                data = self.task.data

            self._update_gnn(data)
            self._update_feature_encoder(data)

    def execute(self):
        with torch.no_grad():
            for local_param, global_param in zip(self.task.model.parameters(), self.message_pool["server"]["gnn_weight"]):
                local_param.data.copy_(global_param)
            for local_param, global_param in zip(self.feature_encoder.parameters(), self.message_pool["server"]["encoder_weight"]):
                local_param.data.copy_(global_param)

        self._local_train()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "gnn_weight": list(self.task.model.parameters()),
            "encoder_weight": list(self.feature_encoder.parameters()),
        }
