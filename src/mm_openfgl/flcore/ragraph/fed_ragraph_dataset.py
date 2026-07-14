
import torch
from torch.utils.data import DataLoader, Dataset
from mm_openfgl.flcore.data import BaseDataHandler

class RAGraphDataset(Dataset):
    def __init__(self, data):
        self.x = data['x']
        self.edge_index = data['edge_index']
        self.y = data['y']
        self.graph_len = data.get('graph_len')

    def __len__(self):
        return len(self.graph_len) if self.graph_len is not None else len(self.y)

    def __getitem__(self, idx):
        return {
            'x': self.x[idx].cuda(),
            'edge_index': self.edge_index[idx].cuda(),
            'y': self.y[idx].cuda(),
            'graph_len': self.graph_len[idx].cuda() if self.graph_len else None
        }

class RAGraphDataHandler(BaseDataHandler):
    def __init__(self, args, data_name, data_dir, client_id, split='train'):
        super().__init__(args, data_name, data_dir)
        self.client_id = client_id
        self.split = split
        self.loader = None
        self.load_data()

    def load_data(self):
        data_path = f"{self.data_dir}/{self.data_name}_client{self.client_id}_{self.split}.pt"
        data = torch.load(data_path)
        self.dataset = RAGraphDataset(data)
        self.loader = DataLoader(
            self.dataset,
            batch_size=self.args.batch_size,
            shuffle=self.split == 'train',
            num_workers=4
        )

    def get_loader(self):
        return self.loader

class RAGraphMultiDataHandler:
    def __init__(self, args, data_name, data_dir, num_clients):
        self.args = args
        self.data_dir = data_dir
        self.num_clients = num_clients
        self.trn_handlers = [
            RAGraphDataHandler(args, data_name, data_dir, cid, 'train')
            for cid in range(num_clients)
        ]
        self.tst_handlers = [
            RAGraphDataHandler(args, data_name, data_dir, cid, 'test')
            for cid in range(num_clients)
        ]

    def get_trn_loader(self, client_id):
        return self.trn_handlers[client_id].get_loader()

    def get_tst_loader(self, client_id):
        return self.tst_handlers[client_id].get_loader()