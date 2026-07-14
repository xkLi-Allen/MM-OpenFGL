import os
import random
from os import path as osp
import numpy as np
from mm_openfgl.data.global_dataset_loader import load_global_dataset
from torch_geometric.data import Dataset
from torch_geometric.utils import remove_self_loops, to_undirected
from scipy.stats import dirichlet
import copy
import torch
import json
import pandas as pd
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer

from mm_openfgl.data.MAGB import MAGB, collate_fn

MAGB_DATASETS = ['Toys', 'Movies', 'Grocery', 'RedditS']
MM_GRAPH_DATASETS = ['ele-fashion', 'sports', 'cloth']

class FGLDataset(Dataset):
    def __init__(self, args, transform=None, pre_transform=None, pre_filter=None):
        """Federated Graph Learning Dataset class.
        This class handles the creation and management of datasets for federated graph learning
        scenarios.

        Args:
            args (Namespace): Arguments specifying the dataset and simulation parameters.
            transform (Optional[Callable]): A function/transform that takes in a Data object
                and returns a transformed version.
            pre_transform (Optional[Callable]): A function/transform that takes in a Data object
                and returns a transformed version before saving to disk.
            pre_filter (Optional[Callable]): A function that takes in a Data object and returns
                a boolean value, indicating whether the data object should be included in the final dataset.
        """
        self.check_args(args)
        self.args = args
        super(FGLDataset, self).__init__(args.root, transform, pre_transform, pre_filter)
        self.load_data()

    
    @property
    def global_root(self) -> str:
        """Get the global root directory for datasets."""
        return osp.join(self.root, "global")
    
    @property
    def distrib_root(self) -> str:
        """Get the distributed root directory for datasets."""
        return osp.join(self.root, "distrib")
    
    
    @property
    def raw_dir(self) -> str:
        """Get the raw directory for datasets."""
        return self.root

    def check_args(self, args):
        """Check the validity of the provided arguments.
        Args:
            args (Namespace): Arguments specifying the dataset and simulation parameters.
        """
        if args.scenario == "subgraph_fl":
            from mm_openfgl.configs.config import supported_datasets, supported_subgraph_fl_simulations, supported_subgraph_fl_task
            for dataset in args.dataset:
                assert dataset in supported_datasets, f"Invalid subgraph_fl dataset '{dataset}'."
            assert args.simulation_mode in supported_subgraph_fl_simulations, f"Invalid subgraph_fl simulation mode '{args.simulation_mode}'."
            assert args.task in supported_subgraph_fl_task, f"Invalid graph_fl task '{args.task}'."
        
        if args.simulation_mode == "graph_fl_cross_domain":
            assert len(args.dataset) == args.num_clients , f"For graph-fl cross domain simulation, the number of clients must be equal to the number of used datasets (args.num_clients={args.num_clients}; used_datasets: {args.dataset})."
        elif args.simulation_mode == "graph_fl_label_skew":
            assert len(args.dataset) == 1, f"For graph-fl label skew simulation, only single dataset is supported."
        elif args.simulation_mode == "subgraph_fl_label_skew":
            assert len(args.dataset) == 1, f"For subgraph-fl label skew simulation, only single dataset is supported."
        elif args.simulation_mode == "subgraph_fl_louvain_plus":
            assert len(args.dataset) == 1, f"For subgraph-fl louvain clustering simulation, only single dataset is supported."
        elif args.simulation_mode == "subgraph_fl_metis_plus":
            assert len(args.dataset) == 1, f"For subgraph-fl metis clustering simulation, only single dataset is supported."
            
        
    
    @property
    def processed_dir(self) -> str:
        """Get the processed directory for datasets."""
        if self.args.simulation_mode in ["subgraph_fl_label_skew", "graph_fl_label_skew"]:
            simulation_name = f"{self.args.simulation_mode}_{self.args.skew_alpha:.2f}"
        elif self.args.simulation_mode in ["subgraph_fl_louvain_plus", "subgraph_fl_louvain"]:
            simulation_name = f"{self.args.simulation_mode}_{self.args.louvain_resolution}"
        elif self.args.simulation_mode in ["subgraph_fl_metis_plus"]:
            simulation_name = f"{self.args.simulation_mode}_{self.args.metis_num_coms}"
        else:
            simulation_name = self.args.simulation_mode
            
        fmt_dataset_list = copy.deepcopy(self.args.dataset_name)
        if isinstance(fmt_dataset_list, str):
            fmt_dataset_list = [fmt_dataset_list]
        fmt_dataset_list = sorted(fmt_dataset_list)
        
        from mm_openfgl.configs.config import get_encoder_tag
        encoder_tag = get_encoder_tag(self.args.dataset)

        return osp.join(self.distrib_root, encoder_tag,
                        "_".join([simulation_name, "_".join(fmt_dataset_list), f"client_{self.args.num_clients}"]))
        
                            
    @property
    def raw_file_names(self):
        """Get the raw file names for the dataset."""
        return []

    @property
    def processed_file_names(self) -> str:
        """Get the processed file names for the dataset."""
        files_names = ["data_{}.pt".format(i) for i in range(self.args.num_clients)]
        return files_names


    def get_client_data(self, client_id):
        """Get the data for a specific client.

        Args:
            client_id (int): The client ID.

        Returns:
            Data: The data object for the client.
        """
        data = torch.load(osp.join(self.processed_dir, "data_{}.pt".format(client_id)),weights_only=False)
        if hasattr(data, "x"):
            data.x = data.x.to(torch.float32)
        if hasattr(data, "y"):
            data.y = data.y.squeeze() # could be int64 (for classification) / float32 (for regression)
        if hasattr(data, "edge_attr"):
            data.edge_index, data.edge_attr = remove_self_loops(*to_undirected(data.edge_index, data.edge_attr))
        else:
            data.edge_index = remove_self_loops(to_undirected(data.edge_index))[0]
        data.edge_index = data.edge_index.to(torch.int64)
        # reset cache
        data._data_list = None
        
        return data

    
    
    def save_client_data(self, data, client_id):
        """Save the data for a specific client.

        Args:
            data (Data): The data object to be saved.
            client_id (int): The client ID.
        """
        torch.save(data, osp.join(self.processed_dir, "data_{}.pt".format(client_id)))

    def process(self):
        """Process the dataset according to the specified simulation mode."""

        global_dataset = load_global_dataset(self.args.dataset.graph_path,self.args.dataset.v_emb_path,
                                                 self.args.dataset.t_emb_path)
        # else:
        #     global_dataset = [load_global_dataset(self.args.dataset.graph_path,self.args.dataset.v_emb_path,
        #                                          self.args.dataset.t_emb_path) for dataset_i in self.args.dataset]
        # print(global_dataset)
        blocks = None
        if not osp.exists(self.processed_dir):
            os.makedirs(self.processed_dir)

        if self.args.simulation_mode == "subgraph_fl_louvain":
            from mm_openfgl.data.simulation import subgraph_fl_louvain
            self.local_data = subgraph_fl_louvain(self.args, global_dataset)
        elif self.args.simulation_mode == "subgraph_fl_metis":
            from mm_openfgl.data.simulation import subgraph_fl_metis
            self.local_data = subgraph_fl_metis(self.args, global_dataset)
        elif self.args.simulation_mode == "sbm":
            from mm_openfgl.data.simulation import balanced_sbm_partition
            self.local_data, blocks = balanced_sbm_partition(self.args, global_dataset)
        elif self.args.simulation_mode == "rdpg":
            from mm_openfgl.data.simulation import balanced_rdpg_partition
            self.local_data, blocks = balanced_rdpg_partition(self.args, global_dataset)
        
        # from mm_openfgl.data.simulation import visualize_partition
        # if blocks is not None:
        #     visualize_partition(self.args, global_dataset, self.local_data, self.args.num_clients,
        #                         blocks, method=self.args.simulation_mode)
        # elif getattr(self.args, "debug", False):
        #     print(f"[FGLDataset] Skip partition visualization: no block assignment returned for simulation_mode={self.args.simulation_mode}.")

        for client_id in range(self.args.num_clients):
            self.local_data[client_id].v_dim = global_dataset.v_dim
            self.local_data[client_id].t_dim = global_dataset.t_dim
            self.save_client_data(self.local_data[client_id], client_id)
            
    
    def save_dataset_description(self):
        """Save the description of the dataset to a file."""
        file_path = os.path.join(self.processed_dir, "description.txt")
        args_str = json.dumps(vars(self.args), indent=4)
        with open(file_path, 'w') as file:
            file.write(args_str)
            print(f"Saved dataset arguments to {file_path}.")


    def _reconstruct_global_from_local(self):
        """Reconstruct a global Data object from local client partitions (fallback)."""
        from torch_geometric.data import Data
        all_x, all_y, v_dim, t_dim = [], [], 0, 0
        max_global_id = 0
        for ld in self.local_data:
            if hasattr(ld, "global_map"):
                max_global_id = max(max_global_id, max(ld.global_map.values()) + 1)
            v_dim = getattr(ld, "v_dim", v_dim)
            t_dim = getattr(ld, "t_dim", t_dim)

        n = max_global_id if max_global_id > 0 else sum(ld.x.shape[0] for ld in self.local_data)
        feat_dim = self.local_data[0].x.shape[1]
        global_x = torch.zeros(n, feat_dim)
        global_y = torch.zeros(n, dtype=torch.long)
        edge_sets = []
        for ld in self.local_data:
            gm = getattr(ld, "global_map", None)
            if gm is not None:
                for loc, glb in gm.items():
                    global_x[glb] = ld.x[loc]
                    global_y[glb] = ld.y[loc]
                glb_ids = torch.tensor([gm[i] for i in range(ld.x.shape[0])], dtype=torch.long)
                src = glb_ids[ld.edge_index[0]]
                dst = glb_ids[ld.edge_index[1]]
                edge_sets.append(torch.stack([src, dst], dim=0))

        edge_index = torch.cat(edge_sets, dim=1) if edge_sets else torch.empty(2, 0, dtype=torch.long)
        data = Data(x=global_x, edge_index=edge_index, y=global_y, v_dim=v_dim, t_dim=t_dim)
        data.num_classes = int(global_y.max().item()) + 1
        return data

    def load_data(self):
        """Load the data for all clients."""
        self.local_data = [self.get_client_data(client_id) for client_id in range(self.args.num_clients)]

        try:
            global_dataset = load_global_dataset(self.args.dataset.graph_path,self.args.dataset.v_emb_path,
                                                     self.args.dataset.t_emb_path)
        except Exception as e:
            print(f"[FGLDataset] load_global_dataset failed ({e}), reconstructing from local data...")
            global_dataset = self._reconstruct_global_from_local()

        if not self.args.modal_iid:
            # 优先使用按比例的模态缺失策略；若未提供，则回退为原 Dirichlet 分配策略
            if hasattr(self.args, "modal_missing_ratio") and self.args.modal_missing_ratio is not None:
                self.apply_modal_missing_by_ratio(
                    self.args.modal_missing_ratio,
                    missing_modal=getattr(self.args, "missing_modal", "random"),
                    apply_level=getattr(self.args, "missing_apply_level", "client"),
                    severity=getattr(self.args, "missing_severity", 1.0),
                )
            else:
                self.Dirichlet_distribution()
        elif self.args.modal != "all":

            for client_id in range(self.args.num_clients):
                self.local_data[client_id] = self.select_modal(self.local_data[client_id],
                                                              modal = 0 if self.args.modal == "vision" else 1)
            global_dataset = self.select_modal(global_dataset,
                                              modal = 0 if self.args.modal == "vision" else 1)
        
        # print(global_dataset)
        self.global_data = global_dataset
        if hasattr(self.global_data, "x"):
            self.global_data.x = self.global_data.x.to(torch.float32)
        if hasattr(self.global_data, "y"):
            self.global_data.y = self.global_data.y.squeeze() # could be int64 (for classification) / float32 (for regression)
        if hasattr(self.global_data, "edge_attr"):
            self.global_data.edge_index, self.global_data.edge_attr = remove_self_loops(*to_undirected(self.global_data.edge_index, self.global_data.edge_attr))
        else:
            self.global_data.edge_index = remove_self_loops(to_undirected(self.global_data.edge_index))[0]
        # reset cache
        self.global_data._data_list = None
            
            
        self.global_data.num_global_classes = global_dataset.num_classes
    
        if self.args.task == "g2text":
            self.distrib_MAGB(dataset_name = self.args.dataset.name, data_root = self.args.dataset.data_root, split_seed = self.args.seed)
        elif self.args.task == "g2image":
            self.distrib_G2Image()
        else:
            self.client_loaders = None
    def select_modal(self, data, modal:int = 2):
        """
        modal: 0 - visual only
               1 - textual only
               2 - both modal
        """
        num_nodes = int(data.x.shape[0]) if hasattr(data, "x") else 0
        if num_nodes > 0:
            data.missing_v_mask = torch.zeros(num_nodes, dtype=torch.bool)
            data.missing_t_mask = torch.zeros(num_nodes, dtype=torch.bool)

        if modal ==0:
            data.x = data.x[:,:data.v_dim]
            data.t_dim = 0
            if num_nodes > 0:
                data.missing_t_mask = torch.ones(num_nodes, dtype=torch.bool)
        elif modal ==1:
            data.x = data.x[:,data.v_dim:data.v_dim + data.t_dim]
            data.v_dim = 0
            if num_nodes > 0:
                data.missing_v_mask = torch.ones(num_nodes, dtype=torch.bool)
        elif modal ==2:
            pass
        return data

    def Dirichlet_distribution(self,alpha = 1.0):
        alpha = [alpha]*3
        client_ids = list(range(self.args.num_clients))
        probabilities = dirichlet.rvs(alpha, size=1)[0]
        sequence = np.random.choice([0, 1, 2], size=self.args.num_clients, p=probabilities)
        for i in range(self.args.num_clients):
            self.local_data[client_ids[i]] = self.select_modal(self.local_data[client_ids[i]], modal=sequence[i])

    def apply_modal_missing_by_ratio(self, ratio: float, missing_modal: str = "random", apply_level: str = "client", severity: float = 1.0):
        """
        按给定比例施加模态缺失。

        参数:
            ratio (float): 取值 [0,1]。
            missing_modal (str): "random" | "vision" | "text"
            apply_level (str): "client" | "node"
        """
        r = max(0.0, min(1.0, float(ratio)))
        sev = max(0.0, float(severity))
        if r <= 0.0 or sev <= 0.0:
            return

        drop_modal = str(missing_modal).lower()
        apply_level = str(apply_level).lower()

        if drop_modal not in ["random", "vision", "text"]:
            drop_modal = "random"
        if apply_level not in ["client", "node"]:
            apply_level = "client"

        # 可复现性
        if hasattr(self.args, "seed") and self.args.seed is not None:
            try:
                seed_val = int(self.args.seed)
                random.seed(seed_val)
                np.random.seed(seed_val)
                torch.manual_seed(seed_val)
            except Exception:
                pass

        def choose_modal_id():
            if drop_modal == "vision":
                return 0
            if drop_modal == "text":
                return 1
            return int(np.random.choice([0, 1]))

        if apply_level == "client":
            num_clients = self.args.num_clients
            if num_clients <= 0:
                return
            target_cnt = int(np.round(r * sev * num_clients))
            target_cnt = max(0, min(num_clients, target_cnt))
            if target_cnt == 0:
                return

            client_ids = list(range(num_clients))
            selected = np.random.choice(client_ids, size=target_cnt, replace=False)
            for cid in selected:
                self.local_data[cid] = self.select_modal(self.local_data[cid], modal=choose_modal_id())
            return

        # node-level: 对每个客户端内部按比例删除指定模态对应特征列
        for cid in range(self.args.num_clients):
            data = self.local_data[cid]
            num_nodes = int(data.x.shape[0])
            if num_nodes <= 0:
                continue

            if not hasattr(data, "missing_v_mask"):
                data.missing_v_mask = torch.zeros(num_nodes, dtype=torch.bool)
            if not hasattr(data, "missing_t_mask"):
                data.missing_t_mask = torch.zeros(num_nodes, dtype=torch.bool)

            target_cnt = int(np.round(r * sev * num_nodes))
            target_cnt = max(0, min(num_nodes, target_cnt))
            if target_cnt == 0:
                continue

            selected_nodes = np.random.choice(np.arange(num_nodes), size=target_cnt, replace=False)
            modal_id = choose_modal_id()

            if modal_id == 0 and getattr(data, "v_dim", 0) > 0:
                data.x[selected_nodes, :data.v_dim] = 0.0
                data.missing_v_mask[selected_nodes] = True
            elif modal_id == 1 and getattr(data, "t_dim", 0) > 0:
                start = data.v_dim
                end = data.v_dim + data.t_dim
                data.x[selected_nodes, start:end] = 0.0
                data.missing_t_mask[selected_nodes] = True

            self.local_data[cid] = data
    
    def len(self):
        """
        返回数据集的大小。
        """
        return len(self.local_data)

    def get(self, idx):
        """
        返回指定索引的数据。

        Args:
            idx (int): 数据索引。

        Returns:
            Data: 数据对象。
        """
        return self.local_data[idx]

    def distrib_MAGB(self,dataset_name: str, data_root: str = '/root/autodl-tmp/MMAG', split_seed: int = 42):
        """Split MAGB CSV rows to per-client loaders according to existing graph partition.

        Assumes each ``local_data`` has ``global_map`` that maps local node ids to
        global node ids (row indices in the CSV). We reuse the MAGB dataset class to
        build torch ``DataLoader``s for train/val/test splits per client.
        """

        csv_path = os.path.join(data_root, dataset_name, f'{dataset_name}.csv')
        df = pd.read_csv(csv_path)

        text_col = next((col for col in ["description1", "description", "DESCRIPTION", "text", "TEXT"] if col in df.columns), None)
        if text_col is None:
            raise ValueError(
                f"No text column found for dataset {dataset_name}. Available columns: {list(df.columns)}"
            )
        valid_mask = (
            df[text_col].notna()
            & (df[text_col].astype(str).str.strip() != "")
            & (df[text_col].astype(str).str.lower() != "nan")
        )
        
        # 获取所有“有效数据”的索引 (Global Indices)
        valid_indices = df[valid_mask].index.to_numpy()

        # Shared tokenizer must match generation LM to avoid embedding OOB
        shared_tokenizer = AutoTokenizer.from_pretrained(self.args.task_config.generation_model, use_fast=False)
        if shared_tokenizer.pad_token is None:
            shared_tokenizer.pad_token = shared_tokenizer.eos_token
        shared_tokenizer.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True

        train_ratio = getattr(self.args.dataset, "train_ratio", 0.6)
        val_ratio = getattr(self.args.dataset, "val_ratio", 0.2)

        self.client_loaders = []
        for client_id in range(self.args.num_clients):
            local_data = self.local_data[client_id]
            if not hasattr(local_data, "global_map"):
                raise AttributeError("Expected local_data to carry a global_map attribute from the partition step.")

            # global_map: dict local_id -> global_id
            node_global_indices = list(local_data.global_map.values())
            # 仅保留在有效掩码中的全局索引，排除空/非法样本
            valid_set = set(valid_indices.tolist())
            node_global_indices = [gid for gid in node_global_indices if gid in valid_set]

            rng = np.random.RandomState(split_seed + client_id)
            rng.shuffle(node_global_indices)

            n = len(node_global_indices)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)

            train_idx = node_global_indices[:n_train]
            val_idx = node_global_indices[n_train:n_train + n_val]
            test_idx = node_global_indices[n_train + n_val:]
            
            train_ds = MAGB(self.args, df, train_idx, shared_tokenizer)
            val_ds = MAGB(self.args, df, val_idx, shared_tokenizer)
            test_ds = MAGB(self.args, df, test_idx, shared_tokenizer)

            loaders = {
                "train_loader": DataLoader(train_ds, batch_size=self.args.batch_size, shuffle=True, collate_fn=collate_fn),
                "val_loader": DataLoader(val_ds, batch_size=self.args.batch_size, shuffle=False, collate_fn=collate_fn),
                "test_loader": DataLoader(test_ds, batch_size=self.args.batch_size, shuffle=False, collate_fn=collate_fn)
            }
            self.client_loaders.append(loaders)

        self.magb_df = df

    def distrib_G2Image(self):
        """Build per-client DataLoaders for graph-to-image generation.

        Re-uses the existing ``task/g2image/dataset.GraphImageTextDataset`` but
        partitions entries according to the graph partition (``global_map``).
        Preprocessing (metadata.jsonl, node_2_asin) is done once via
        ``task/g2image/process.preprocess_dataset``.
        """
        from transformers import CLIPTokenizer
        from mm_openfgl.task.g2image.dataset import GraphImageTextDataset
        from mm_openfgl.task.g2image.GraphAdapter import PadToSquare
        from mm_openfgl.configs.config import load_yaml_to_namespace

        cfg = self.args.task_config
        if cfg is None:
            cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "../configs/task/g2image.yaml")
            cfg = load_yaml_to_namespace(cfg_path)
            self.args.task_config = cfg

        dataset_name = self.args.dataset.name
        data_root = self.args.dataset.data_root
        save_data_path = os.path.join(data_root, dataset_name)

        processed_marker = os.path.join(save_data_path, "processed", "node_2_asin.pt")
        train_meta = os.path.join(save_data_path, "train", "metadata.jsonl")
        if not (os.path.exists(processed_marker) and os.path.exists(train_meta)):
            from mm_openfgl.task.g2image.process import preprocess_dataset
            from types import SimpleNamespace
            from omegaconf import OmegaConf
            proc_cfg = OmegaConf.create({
                "dataset": {
                    "name": dataset_name,
                    "graph_path": self.args.dataset.graph_path,
                    "text_path": os.path.join(data_root, dataset_name, f"{dataset_name}.csv"),
                },
                "task": {
                    "train_ratio": getattr(self.args.dataset, "train_ratio", 0.8),
                    "save_data_path": save_data_path,
                },
            })
            preprocess_dataset(proc_cfg)

        node_2_asin = torch.load(processed_marker)

        tokenizer = CLIPTokenizer.from_pretrained(cfg.pretrained_model_name_or_path, subfolder="tokenizer")
        resolution = getattr(cfg, "resolution", 256)
        neighbor_num = getattr(cfg, "neighbor_num", 4)
        image_path = getattr(self.args.dataset, "image_path",
                             os.path.join(data_root, dataset_name,
                                          f"{dataset_name}Images_extracted", f"{dataset_name}Images"))

        center_transforms = transforms.Compose([
            PadToSquare(fill=(resolution, resolution, resolution), padding_mode="constant"),
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])
        neighbor_transforms = transforms.Compose([
            PadToSquare(fill=(resolution, resolution, resolution), padding_mode="constant"),
            transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
        ])

        import json
        all_entries = {}
        for split_dir in ["train", "test"]:
            meta_path = os.path.join(save_data_path, split_dir, "metadata.jsonl")
            if not os.path.exists(meta_path):
                continue
            with open(meta_path) as f:
                for line in f:
                    entry = json.loads(line)
                    center_id = int(entry["center"])
                    all_entries[center_id] = entry

        train_ratio = getattr(self.args.dataset, "train_ratio", 0.6)
        val_ratio = getattr(self.args.dataset, "val_ratio", 0.2)

        def _g2i_collate(examples):
            pv = torch.stack([e["pixel_values"] for e in examples]).contiguous().float()
            npv = torch.stack([e["neighbor_pixel_values"] for e in examples]).contiguous().float()
            iids = torch.stack([e["input_ids"] for e in examples])
            nm = torch.stack([e["neighbor_mask"] for e in examples])
            nidx = []
            for e in examples:
                nidx.extend(e["neighbor_idx"])
            return {"pixel_values": pv, "neighbor_pixel_values": npv,
                    "input_ids": iids, "neighbor_mask": nm, "neighbor_idx": nidx}

        self.client_loaders = []
        for client_id in range(self.args.num_clients):
            local_data = self.local_data[client_id]
            if not hasattr(local_data, "global_map"):
                raise AttributeError("local_data missing global_map")

            node_ids = list(local_data.global_map.values())
            node_ids = [nid for nid in node_ids if nid in all_entries]

            rng = np.random.RandomState(self.args.seed + client_id)
            rng.shuffle(node_ids)

            n = len(node_ids)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)

            client_dir = os.path.join(save_data_path, f"client_{client_id}")
            for split_name, ids in [("train", node_ids[:n_train]),
                                    ("val", node_ids[n_train:n_train + n_val]),
                                    ("test", node_ids[n_train + n_val:])]:
                split_dir = os.path.join(client_dir, split_name)
                os.makedirs(split_dir, exist_ok=True)
                meta_path = os.path.join(split_dir, "metadata.jsonl")
                with open(meta_path, "w") as f:
                    for nid in ids:
                        if nid in all_entries:
                            f.write(json.dumps(all_entries[nid]) + "\n")

            batch_size = getattr(cfg, "train_batch_size", self.args.batch_size)

            class _SimpleArgs:
                pass
            simple_args = _SimpleArgs()
            simple_args.save_data_path = save_data_path

            loaders = {}
            for split_name in ["train", "val", "test"]:
                split_dir = os.path.join(client_dir, split_name)
                meta_path = os.path.join(split_dir, "metadata.jsonl")
                if not os.path.exists(meta_path):
                    continue
                ds = GraphImageTextDataset(
                    neighbor_num, split_dir, image_path,
                    "center", "text", "neighbors",
                    tokenizer, center_transforms, neighbor_transforms,
                    simple_args
                )
                is_train = (split_name == "train")
                loaders[f"{split_name}_loader"] = DataLoader(
                    ds, batch_size=batch_size, shuffle=is_train,
                    collate_fn=_g2i_collate, num_workers=0
                )
            self.client_loaders.append(loaders)


class ModalGenFGLDataset(FGLDataset):
    def __init__(self, args, transform=None, pre_transform=None, pre_filter=None):
        super(ModalGenFGLDataset, self).__init__(args, transform, pre_transform, pre_filter)
        # df = self.load_MAGB(args.dataset.name, args.dataset.data_root, split_seed=args.seed)
        self.distrib_MAGB(args.dataset.name, args.dataset.data_root, split_seed=args.seed)


    def load_MAGB(self,dataset_name: str, data_root: str = '/root/autodl-tmp/MMAG', split_seed: int = 42):
        if not isinstance(dataset_name, str):
            raise ValueError('dataset_name must be a string')

        csv_path = os.path.join(data_root, dataset_name, f'{dataset_name}.csv')
        df = pd.read_csv(csv_path)

        text_col = next((col for col in ["description1", "description", "DESCRIPTION", "text", "TEXT"] if col in df.columns), None)
        if text_col is None:
            raise ValueError(
                f"No text column found for dataset {dataset_name}. Available columns: {list(df.columns)}"
            )
        valid_mask = (
            df[text_col].notna()
            & (df[text_col].astype(str).str.strip() != "")
            & (df[text_col].astype(str).str.lower() != "nan")
        )
        
        # 获取所有“有效数据”的索引 (Global Indices)
        valid_indices = df[valid_mask].index.to_numpy()
        
        dropped = len(df) - len(valid_indices)
        if dropped > 0:
            print(f"[G2Image] {len(valid_indices)}/{len(df)} valid nodes (dropped {dropped} empty).")
        
        return df

    


            
