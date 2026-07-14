import torch
from torch.utils.data import DataLoader, Dataset
from mm_openfgl.flcore.data import BaseDataHandler

class DataHandler(BaseDataHandler):
    def __init__(self, args, data_name, data_dir, split='train'):
        super().__init__(args, data_name, data_dir)
        self.split = split
        self.data = None
        self.loader = None
        self.load_data()

    def load_data(self):
        data_path = f"{self.data_dir}/{self.data_name}_{self.split}.pt"
        self.data = torch.load(data_path)
        self.dataset = self.build_dataset(self.data)
        self.loader = DataLoader(
            self.dataset,
            batch_size=self.args.batch,
            shuffle=self.split == 'train',
            num_workers=4
        )

    def build_dataset(self, data):
        class GraphDataset(Dataset):
            def __init__(self, data):
                self.x = data['x']
                self.edge_index = data['edge_index']
                self.y = data['y']
            def __len__(self):
                return len(self.y)
            def __getitem__(self, idx):
                return {'x': self.x[idx], 'edge_index': self.edge_index[idx], 'y': self.y[idx]}
        return GraphDataset(data)

    def get_loader(self):
        return self.loader

class MultiDataHandler:
    def __init__(self, args, trn_datasets, tst_datasets_group, data_dir):
        self.args = args
        self.data_dir = data_dir
        self.trn_handlers = [DataHandler(args, data, data_dir, 'train') for data in trn_datasets]
        self.tst_handlers_group = [
            [DataHandler(args, data, data_dir, 'test') for data in group]
            for group in tst_datasets_group
        ]
        self.make_joint_trn_loader()

    def make_joint_trn_loader(self):
        from torch.utils.data import ConcatDataset
        joint_dataset = ConcatDataset([h.dataset for h in self.trn_handlers])
        self.joint_trn_loader = DataLoader(
            joint_dataset,
            batch_size=self.args.batch,
            shuffle=True,
            num_workers=4
        )

    def get_trn_loader(self, idx):
        return self.trn_handlers[idx].get_loader()

    def get_tst_loader(self, group_idx, idx):
        return self.tst_handlers_group[group_idx][idx].get_loader()