import torch
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.model.anygraph_model import AnyGraph
from mm_openfgl.utils.basic_utils import get_state_dict
from data_loader import DataHandler

class AnyGraphClient(BaseClient):
    """Client for the AnyGraph federated learning algorithm.

    AnyGraph is a general-purpose graph federated learning method. Each client
    trains an AnyGraph model locally using cross-entropy loss on batched data,
    then sends the full model state dict to the server for aggregation.
    """

    def __init__(self, args, client_id, data_name, data_dir, message_pool, device):
        """Initializes the AnyGraph client.

        Args:
            args: Configuration arguments containing hyperparameters (e.g., lr).
            client_id: Unique identifier for this client.
            data_name: Name of the dataset assigned to this client.
            data_dir: Directory path where dataset files are stored.
            message_pool: Shared message pool for client-server communication.
            device: Torch device (CPU or GPU) for computation.
        """
        super(AnyGraphClient, self).__init__(args, client_id, data_name, data_dir, message_pool, device)
        self.model = AnyGraph().to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=args.lr)
        self.data_handler = DataHandler(args, data_name, data_dir, 'train')
        self.train_loader = self.data_handler.get_loader()
        self.test_handler = DataHandler(args, data_name, data_dir, 'test')
        self.test_loader = self.test_handler.get_loader()

    def execute(self):
        """Executes local training for the current communication round.

        Trains the AnyGraph model on local batch data for a number of epochs
        using cross-entropy loss.
        """
        self.model.train()
        for epoch in range(self.args.epoch):
            for batch in self.train_loader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                self.optimizer.zero_grad()
                output = self.model(batch['x'])
                loss = F.cross_entropy(output.mean(dim=0), batch['y'])
                loss.backward()
                self.optimizer.step()

    def send_message(self):
        """Sends the local model state dict to the server via the message pool."""
        self.message_pool.send(self.client_id, get_state_dict(self.model))