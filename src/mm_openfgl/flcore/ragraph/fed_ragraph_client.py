import torch
import torch.optim as optim
from mm_openfgl.flcore.base import BaseClient
from fed_ragraph_model import RAGraph, PrePrompt
from fed_ragraph_dataset import RAGraphDataHandler
from mm_openfgl.utils.basic_utils import get_state_dict

class FedRAGraphClient(BaseClient):
    """
    FedRAGraphClient implements the client-side logic for the RAGraph (Retrieval-Augmented
    Graph) algorithm. Uses a pretrained PrePrompt encoder and an RAGraph model that builds
    a resource over training data. Client loads pretrained weights, trains locally, and
    sends full model state dict to the server.
    """
    def __init__(self, args, client_id, data_name, data_dir, message_pool, device):
        super().__init__(args, client_id, data_name, data_dir, message_pool, device)
        self._init_components()

    def _init_components(self):
        self.trn_handler = RAGraphDataHandler(self.args, self.data_name, self.data_dir, self.client_id, 'train')
        self.tst_handler = RAGraphDataHandler(self.args, self.data_name, self.data_dir, self.client_id, 'test')
        self.trn_loader = self.trn_handler.get_loader()
        self.tst_loader = self.tst_handler.get_loader()

        self.pretrain_model = PrePrompt(
            n_in=self.args.n_feat,
            n_h=self.args.emb_size,
            num_layers=1,
            dropout=self.args.dropout
        ).to(self.device)
        self.pretrain_model.load_state_dict(torch.load(self.args.pretrain_path))

        self.model = RAGraph(
            pretrain_model=self.pretrain_model,
            num_class=self.args.n_class,
            emb_size=self.args.emb_size,
            graph_hop=self.args.graph_hop,
            finetune=self.args.finetune,
            noise_finetune=self.args.noise_finetune
        ).to(self.device)

        self.model.build_resource(self.trn_loader)

        self.optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)

    def execute(self):
        self._sync_with_server()
        self._local_train()
        return {"status": "completed", "client_id": self.client_id}

    def _sync_with_server(self):
        if "server" in self.message_pool:
            server_data = self.message_pool["server"]
            if "model" in server_data:
                self.model.load_state_dict(server_data["model"])

    def _local_train(self):
        self.model.train()
        for epoch in range(self.args.local_epochs):
            total_loss = 0.0
            for batch in self.trn_loader:
                self.optimizer.zero_grad()
                x, edge_index, y = batch['x'], batch['edge_index'], batch['y']
                _, loss = self.model(x, edge_index, y, mode='train')
                loss.backward()
                self.optimizer.step()
                total_loss += loss.item()
            print(f"Client {self.client_id} Epoch {epoch} Loss: {total_loss/len(self.trn_loader):.4f}")

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
            'num_samples': len(self.trn_handler.dataset),
            'model': get_state_dict(self.model),
            'client_id': self.client_id
        }