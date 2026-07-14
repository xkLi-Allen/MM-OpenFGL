import torch
from mm_openfgl.flcore.base import BaseServer
from fed_ragraph_model import RAGraph, PrePrompt
from fed_ragraph_dataset import RAGraphMultiDataHandler
from mm_openfgl.utils.basic_utils import get_state_dict, set_state_dict

class FedRAGraphServer(BaseServer):
    """
    FedRAGraphServer implements the server-side logic for the RAGraph (Retrieval-Augmented
    Graph) algorithm. Aggregates model state dicts from clients using weighted averaging,
    then evaluates the aggregated model on all client test sets.
    """
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device)
        self._init_components()

    def _init_components(self):
        self.data_handler = RAGraphMultiDataHandler(
            self.args, self.args.data_name, self.data_dir, self.args.n_clients
        )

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

        self.sampled_clients = list(range(self.args.n_clients))

    def execute(self):
        total_samples = sum([self.message_pool[f"client_{cid}"]['num_samples'] for cid in self.sampled_clients])
        global_state = self.model.state_dict()

        for key in global_state.keys():
            global_state[key].zero_()
            for cid in self.sampled_clients:
                client_data = self.message_pool[f"client_{cid}"]
                weight = client_data['num_samples'] / total_samples
                global_state[key] += weight * client_data['model'][key].to(self.device)

        self.model.load_state_dict(global_state)
        self._global_evaluate()

    def _global_evaluate(self):
        self.model.eval()
        total_acc = 0.0
        total_cnt = 0
        with torch.no_grad():
            for cid in self.sampled_clients:
                loader = self.data_handler.get_tst_loader(cid)
                for batch in loader:
                    x, edge_index, y = batch['x'], batch['edge_index'], batch['y']
                    logit = self.model(x, edge_index)
                    pred = torch.argmax(logit, dim=1)
                    total_acc += (pred == torch.argmax(y.squeeze(0), dim=1)).sum().item()
                    total_cnt += y.shape[1]
        print(f"Global Test Accuracy: {total_acc/total_cnt:.4f}")

    def send_message(self):
        self.message_pool["server"] = {
            "model": get_state_dict(self.model)
        }