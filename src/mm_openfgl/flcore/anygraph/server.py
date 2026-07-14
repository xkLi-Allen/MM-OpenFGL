import torch
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.model.anygraph_model import AnyGraph
from mm_openfgl.utils.basic_utils import get_state_dict, set_state_dict
from data_loader import MultiDataHandler

class AnyGraphServer(BaseServer):
    """Server for the AnyGraph federated learning algorithm.

    Receives model state dicts from all clients, averages them (FedAvg-style
    aggregation), validates the global model on grouped test datasets, and
    broadcasts the updated global model back to clients.
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        """Initializes the AnyGraph server.

        Args:
            args: Configuration arguments containing hyperparameters (e.g., lr).
            global_data: Dictionary with global train/test dataset references.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super(AnyGraphServer, self).__init__(args, global_data, data_dir, message_pool, device)
        self.model = AnyGraph().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        self.data_handler = MultiDataHandler(
            args,
            trn_datasets=global_data['trn'],
            tst_datasets_group=global_data['tst_groups'],
            data_dir=data_dir
        )

    def execute(self):
        """Executes one round of server-side aggregation and validation.

        Collects client state dicts, aggregates them by averaging, and
        validates the resulting global model on test datasets.
        """
        client_states = [self.message_pool.recv(cid) for cid in self.client_ids]
        self.aggregate(client_states)
        self.validate()

    def aggregate(self, client_states):
        """Aggregates client model parameters by element-wise averaging.

        Args:
            client_states: List of state dicts received from participating clients.
        """
        global_state = self.model.state_dict()
        for k in global_state.keys():
            global_state[k] = torch.mean(torch.stack([s[k] for s in client_states]), dim=0)
        self.model.load_state_dict(global_state)

    def validate(self):
        """Evaluates the global model on grouped test datasets.

        Iterates over each test dataset group and computes the cross-entropy
        loss in evaluation mode (no gradient computation).
        """
        self.model.eval()
        with torch.no_grad():
            for group_idx in range(len(self.data_handler.tst_handlers_group)):
                for loader in self.data_handler.tst_handlers_group[group_idx]:
                    for batch in loader.get_loader():
                        batch = {k: v.to(self.device) for k, v in batch.items()}
                        output = self.model(batch['x'])
                        loss = F.cross_entropy(output.mean(dim=0), batch['y'])

    def send_message(self):
        """Broadcasts the global model state dict to all clients."""
        for cid in self.client_ids:
            self.message_pool.send(cid, get_state_dict(self.model))