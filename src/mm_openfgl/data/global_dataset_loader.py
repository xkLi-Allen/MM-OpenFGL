from os import path as osp
from typing import Callable, List, Optional
import torch
import torch_geometric
from torch_geometric.data import Data, InMemoryDataset
from torch_geometric.transforms import OneHotDegree
import pickle
from torch_geometric.utils import from_scipy_sparse_matrix
import numpy as np
from torch_geometric.utils import coalesce, remove_self_loops
from typing import Dict, List, Optional, Tuple
try:
    import dgl
except (ImportError, FileNotFoundError, OSError):
    dgl = None
import shutil
from sklearn.cluster import KMeans

from mm_openfgl.model.vq import kmeans  # For file operations

def _load_dgl_graph(graph_path, self_loop=True, undirected=True):
    """Load graph via DGL (preferred) or fallback to raw torch.load."""
    if dgl is not None:
        graph = dgl.load_graphs(graph_path)[0][0]
        if undirected:
            graph = dgl.add_reverse_edges(graph)
        if self_loop:
            graph = graph.remove_self_loop().add_self_loop()
        src, dst = graph.edges()
        edge_index = torch.stack([src, dst], dim=0)
        try:
            y = graph.ndata["label"]
        except Exception:
            y = None
        return edge_index, y

    raw = torch.load(graph_path, map_location="cpu", weights_only=False)
    if isinstance(raw, (list, tuple)) and len(raw) >= 1:
        raw = raw[0]
    if isinstance(raw, dict):
        gdata = raw.get("graph_data", raw)
        if "edges_src" in gdata and "edges_dst" in gdata:
            src = torch.as_tensor(gdata["edges_src"])
            dst = torch.as_tensor(gdata["edges_dst"])
        elif "edge_index" in gdata:
            ei = torch.as_tensor(gdata["edge_index"])
            src, dst = ei[0], ei[1]
        else:
            raise ValueError(f"Cannot parse edge data from {graph_path}")
        y = gdata.get("label", gdata.get("labels", None))
        if y is not None:
            y = torch.as_tensor(y)
    elif hasattr(raw, "edges"):
        src, dst = raw.edges()
        edge_index = torch.stack([torch.as_tensor(src), torch.as_tensor(dst)], dim=0)
        y = getattr(raw, "ndata", {}).get("label", None)
        if y is not None:
            y = torch.as_tensor(y)
        if undirected:
            rev = torch.stack([edge_index[1], edge_index[0]], dim=0)
            edge_index = torch.cat([edge_index, rev], dim=1)
        if self_loop:
            from torch_geometric.utils import add_self_loops, remove_self_loops
            edge_index, _ = remove_self_loops(edge_index)
            edge_index, _ = add_self_loops(edge_index)
        return edge_index, y
    else:
        raise ValueError(f"Unsupported graph format in {graph_path}: {type(raw)}")

    edge_index = torch.stack([src, dst], dim=0)
    if undirected:
        rev = torch.stack([edge_index[1], edge_index[0]], dim=0)
        edge_index = torch.cat([edge_index, rev], dim=1)
    if self_loop:
        from torch_geometric.utils import add_self_loops, remove_self_loops
        edge_index, _ = remove_self_loops(edge_index)
        edge_index, _ = add_self_loops(edge_index)
    return edge_index, y


def load_global_dataset(graph_path, v_emb_path, t_emb_path, self_loop=True, undirected=True):
    """Load a global dataset based on the given scenario and dataset name.

    Args:
        graph_path (str): Path to the graph file.
        v_emb_path (str): Path to the visual embedding file.
        t_emb_path (str): Path to the text embedding file.
        self_loop (bool): Whether to add self-loops to the graph. Default is True.
        undirected (bool): Whether to convert the graph to undirected. Default is True.

    Returns:
        Dataset: The loaded dataset object.
    """
    edge_index, y_from_graph = _load_dgl_graph(graph_path, self_loop, undirected)
        # 嵌入、标签
    # v_x = torch.load(v_emb_path)
    # t_x = torch.load(t_emb_path)
    v_x = torch.from_numpy(np.load(v_emb_path)).to(torch.float32)
    t_x = torch.from_numpy(np.load(t_emb_path)).to(torch.float32)
    max_val_v = torch.finfo(v_x.dtype).max  # 获取该数据类型最大有限值
    min_val_v = torch.finfo(v_x.dtype).min  # 获取最小有限值
    max_val_t = torch.finfo(t_x.dtype).max  # 获取该数据类型最大有限值
    min_val_t = torch.finfo(t_x.dtype).min  # 获取最小有限值
    #v_x = torch.nan_to_num(v_x, nan=0.0, posinf=max_val_v, neginf=min_val_v)
    #t_x = torch.nan_to_num(t_x, nan=0.0, posinf=max_val_t, neginf=min_val_t)
    v_x = torch.nan_to_num(v_x, nan=0.0, posinf=0.0, neginf=0.0)
    t_x = torch.nan_to_num(t_x, nan=0.0, posinf=0.0, neginf=0.0)
    
    x = torch.cat([v_x, t_x], dim=1)
    if y_from_graph is not None:
        y = y_from_graph
    else:
        kmeans_model = KMeans(n_clusters=10)
        y = torch.tensor(kmeans_model.fit_predict(x.numpy()), dtype=torch.long)

    num_nodes = x.size(0)
    if edge_index.max() >= num_nodes:
        mask = (edge_index[0] < num_nodes) & (edge_index[1] < num_nodes)
        edge_index = edge_index[:, mask]

    data = Data(x=x,v_dim=v_x.size(1),t_dim=t_x.size(1),edge_index=edge_index,y=y)
    data.x = x  # 显式注册 node feature，供 NeighborLoader 访问
    data.num_classes = int(y.max().item()) + 1
    return data



def cat(seq: List[Optional[torch.Tensor]]) -> Optional[torch.Tensor]:
    values = [v for v in seq if v is not None]
    values = [v for v in values if v.numel() > 0]
    values = [v.unsqueeze(-1) if v.dim() == 1 else v for v in values]
    return torch.cat(values, dim=-1) if len(values) > 0 else None


def split(data: Data, batch: torch.Tensor) -> Tuple[Data, Dict[str, torch.Tensor]]:
    node_slice = torch.cumsum(torch.from_numpy(np.bincount(batch)), dim=0)

    assert data.edge_index is not None
    row, _ = data.edge_index
    edge_slice = torch.cumsum(torch.from_numpy(np.bincount(batch[row])), dim=0)

    # Edge indices should start at zero for every graph.
    data.edge_index -= node_slice[batch[row]].unsqueeze(0)

    slices = {'edge_index': edge_slice}
    if data.x is not None:
        slices['x'] = node_slice
    else:
        # Imitate `collate` functionality:
        data._num_nodes = torch.bincount(batch).tolist()
        data.num_nodes = batch.numel()
    if data.edge_attr is not None:
        slices['edge_attr'] = edge_slice
    if data.y is not None:
        assert isinstance(data.y, torch.Tensor)
        if data.y.size(0) == batch.size(0):
            slices['y'] = node_slice
        else:
            slices['y'] = torch.arange(0, int(batch[-1]) + 2, dtype=torch.long)

    return data, slices


class hERGDataset(InMemoryDataset):
    url = "https://fedmol.s3-us-west-1.amazonaws.com/datasets/herg/herg.zip"


    def __init__(
        self,
        root: str,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        pre_filter: Optional[Callable] = None,
        force_reload: bool = False,
        use_node_attr: bool = False,
        use_edge_attr: bool = False,
    ) -> None:
        self.name = "hERG"
        super().__init__(root, transform, pre_transform, pre_filter,
                         force_reload=force_reload)

        out = torch.load(self.processed_paths[0])
        if not isinstance(out, tuple) or len(out) < 3:
            raise RuntimeError(
                "The 'data' object was created by an older version of PyG. "
                "If this error occurred while loading an already existing "
                "dataset, remove the 'processed/' directory in the dataset's "
                "root folder and try again.")
        assert len(out) == 3 or len(out) == 4

        if len(out) == 3:  # Backward compatibility.
            data, self.slices, self.sizes = out
            data_cls = Data
        else:
            data, self.slices, self.sizes, data_cls = out

        if not isinstance(data, dict):  # Backward compatibility.
            self.data = data
        else:
            self.data = data_cls.from_dict(data)

        assert isinstance(self._data, Data)
        if self._data.x is not None and not use_node_attr:
            num_node_attributes = self.num_node_attributes
            self._data.x = self._data.x[:, num_node_attributes:]
        if self._data.edge_attr is not None and not use_edge_attr:
            num_edge_attrs = self.num_edge_attributes
            self._data.edge_attr = self._data.edge_attr[:, num_edge_attrs:]

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, self.name, "raw")

    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, self.name, "processed")

    @property
    def num_node_labels(self) -> int:
        return self.sizes['num_node_labels']

    @property
    def num_node_attributes(self) -> int:
        return self.sizes['num_node_attributes']

    @property
    def num_edge_labels(self) -> int:
        return self.sizes['num_edge_labels']

    @property
    def num_edge_attributes(self) -> int:
        return self.sizes['num_edge_attributes']

    @property
    def raw_file_names(self) -> List[str]:
        names = ['adjacency_matrices.pkl', 'edge_feature_matrices.pkl', 'feature_matrices.pkl', 'labels.npy', 'smiles.pkl']
        return names

    @property
    def processed_file_names(self) -> str:
        return 'data.pt'

    def download(self) -> None:
        shutil.copy(self.url, self.raw_dir)  # Example replacement

    def process(self) -> None:
        with open(osp.join(self.raw_dir, "adjacency_matrices.pkl"), 'rb') as file:
            csr_adj_list = pickle.load(file)
        edge_index_list = []
        num_nodes_list = []
        ptr = 0
        for csr_adj in csr_adj_list:
            edge_index_i, _ = from_scipy_sparse_matrix(csr_adj)            
            source = edge_index_i[0, :]
            target = edge_index_i[1, :]
            selected = source <= target
            edge_index_i = edge_index_i[:, selected]            
            edge_index_list.append(edge_index_i + ptr)
            ptr += csr_adj.shape[0]
            num_nodes_list.append(csr_adj.shape[0])
            
        edge_index = torch.hstack(edge_index_list)

        num_graphs = len(num_nodes_list)
        batch = torch.hstack([torch.tensor([graph_i] * num_nodes_list[graph_i]) for graph_i in range(num_graphs)])

        with open(osp.join(self.raw_dir, "feature_matrices.pkl"), 'rb') as file:
            node_feature_list = pickle.load(file)
        node_attribute = torch.vstack([torch.tensor(node_feature_np) for node_feature_np in node_feature_list])  


        node_label = torch.empty((batch.size(0), 0))

        
        with open(osp.join(self.raw_dir, "edge_feature_matrices.pkl"), 'rb') as file:
            edge_feature_list = pickle.load(file)
        edge_attribute = torch.vstack([torch.tensor(edge_feature_np)[:, 2:] for edge_feature_np in edge_feature_list])

        edge_label = torch.empty((edge_index.size(1), 0))


        x = cat([node_attribute, node_label])
        edge_attr = cat([edge_attribute, edge_label])

        graph_feature_np = np.load(osp.join(self.raw_dir, "labels.npy"))
        y = torch.tensor(graph_feature_np).squeeze()


        num_nodes = int(edge_index.max()) + 1 if x is None else x.size(0)
        edge_index, edge_attr = remove_self_loops(edge_index, edge_attr)
        edge_index, edge_attr = coalesce(edge_index, edge_attr, num_nodes)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)
        data, slices = split(data, batch)

        sizes = {
            'num_node_attributes': node_attribute.size(-1),
            'num_node_labels': node_label.size(-1),
            'num_edge_attributes': edge_attribute.size(-1),
            'num_edge_labels': edge_label.size(-1),
        }

        self.data = data
        self.slices = slices

        if self.pre_filter is not None or self.pre_transform is not None:
            data_list = [self.get(idx) for idx in range(len(self))]

            if self.pre_filter is not None:
                data_list = [d for d in data_list if self.pre_filter(d)]

            if self.pre_transform is not None:
                data_list = [self.pre_transform(d) for d in data_list]

            self.data, self.slices = self.collate(data_list)
            self._data_list = None  # Reset cache.

        assert isinstance(self._data, Data)
        torch.save(
            (self._data.to_dict(), self.slices, sizes, self._data.__class__),
            self.processed_paths[0],
        )

    def __repr__(self) -> str:
        return f'{self.name}({len(self)})'


class WikiPages(InMemoryDataset):
    url = "https://data.dgl.ai/dataset"

    def __init__(
        self,
        root: str,
        name: str,
        transform: Optional[Callable] = None,
        pre_transform: Optional[Callable] = None,
        force_reload: bool = False,
    ) -> None:
        self.name = name # [chameleon, squirrel]

        super().__init__(root, transform, pre_transform,
                         force_reload=force_reload)
        self.load(self.processed_paths[0])

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, self.name, 'raw')

    @property
    def processed_dir(self) -> str:
        return osp.join(self.root, self.name, 'processed')

    @property
    def raw_file_names(self) -> List[str]:
        return ["out1_graph_edges.txt", "out1_node_feature_label.txt"]

    @property
    def processed_file_names(self) -> str:
        return 'data.pt'

    def download(self) -> None:
        shutil.copy(f"{self.url}/{self.name.lower()}.zip", self.raw_dir)  # Example replacement
        shutil.unpack_archive(f"{self.raw_dir}/{self.name.lower()}.zip", self.raw_dir)

    def process(self) -> None:
        edge_index_path = osp.join(self.raw_dir, "out1_graph_edges.txt")
        data_list = []
        with open(edge_index_path, 'r') as file:
            # Skip the header
            next(file)
            for line in file:
                data_list.append([int(number) for number in line.split()])
        edge_index = torch.tensor(data_list).long().T

        node_feature_label_path = osp.join(self.raw_dir, "out1_node_feature_label.txt")
        node_feature_list = []
        node_label_list = []
        with open(node_feature_label_path, 'r') as file:
            # Skip the header
            next(file)
            for line in file:
                node_id, feature, label = line.strip().split('\t')
                node_feature_list.append([int(num) for num in feature.split(',')])
                node_label_list.append(int(label))
        x = torch.tensor(node_feature_list)
        y = torch.tensor(node_label_list)
        data = Data(x=x, edge_index=edge_index, y=y)
        
        
        data = data if self.pre_transform is None else self.pre_transform(data)
        self.save([data], self.processed_paths[0])

    def __repr__(self) -> str:
        return f'{self.name}()'





# class OAGDataset(InMemoryDataset):
#     names = {
#         'acm': 'ACM',
#         'dblp': 'DBLP',
#         'freebase': 'Freebase',
#         'imdb': 'IMDB',
#     }

#     file_ids = {
#         'acm': '1xbJ4QE9pcDJOcALv7dYhHDCPITX2Iddz',
#         'dblp': '1fLLoy559V7jJaQ_9mQEsC06VKd6Qd3SC',
#         'freebase': '1vw-uqbroJZfFsWpriC1CWbtHCJMGdWJ7',
#         'imdb': '18qXmmwKJBrEJxVQaYwKTL3Ny3fPqJeJ2',
#     }

#     def __init__(
#         self,
#         root: str,
#         name: str,
#         transform: Optional[Callable] = None,
#         pre_transform: Optional[Callable] = None,
#         force_reload: bool = False,
#     ) -> None:
#         self.name = name.lower()
#         assert self.name in set(self.names.keys())
#         super().__init__(root, transform, pre_transform,
#                          force_reload=force_reload)
#         self.load(self.processed_paths[0], data_cls=HeteroData)

#     @property
#     def raw_dir(self) -> str:
#         return osp.join(self.root, self.name, 'raw')

#     @property
#     def processed_dir(self) -> str:
#         return osp.join(self.root, self.name, 'processed')

#     @property
#     def raw_file_names(self) -> List[str]:
#         x = ['info.dat', 'node.dat', 'link.dat', 'label.dat', 'label.dat.test']
#         return [osp.join(self.names[self.name], f) for f in x]

#     @property
#     def processed_file_names(self) -> str:
#         return 'data.pt'

#     def download(self) -> None:
#         id = self.file_ids[self.name]
#         path = download_google_url(id, self.raw_dir, 'data.zip')
#         extract_zip(path, self.raw_dir)
#         os.unlink(path)

#     def process(self) -> None:
#         data = HeteroData()

#         # node_types = {0: 'paper', 1, 'author', ...}
#         # edge_types = {0: ('paper', 'cite', 'paper'), ...}
#         if self.name in ['acm', 'dblp', 'imdb']:
#             with open(self.raw_paths[0], 'r') as f:  # `info.dat`
#                 info = json.load(f)
#             n_types = info['node.dat']['node type']
#             n_types = {int(k): v for k, v in n_types.items()}
#             e_types = info['link.dat']['link type']
#             e_types = {int(k): tuple(v.values()) for k, v in e_types.items()}
#             for key, (src, dst, rel) in e_types.items():
#                 src, dst = n_types[int(src)], n_types[int(dst)]
#                 rel = rel.split('-')[1]
#                 rel = rel if rel != dst and rel[1:] != dst else 'to'
#                 e_types[key] = (src, rel, dst)
#             num_classes = len(info['label.dat']['node type']['0'])
#         elif self.name in ['freebase']:
#             with open(self.raw_paths[0], 'r') as f:  # `info.dat`
#                 info = f.read().split('\n')
#             start = info.index('TYPE\tMEANING') + 1
#             end = info[start:].index('')
#             n_types = [v.split('\t\t') for v in info[start:start + end]]
#             n_types = {int(k): v.lower() for k, v in n_types}

#             e_types = {}
#             start = info.index('LINK\tSTART\tEND\tMEANING') + 1
#             end = info[start:].index('')
#             for key, row in enumerate(info[start:start + end]):
#                 row = row.split('\t')[1:]
#                 src, dst, rel = [v for v in row if v != '']
#                 src, dst = n_types[int(src)], n_types[int(dst)]
#                 rel = rel.split('-')[1]
#                 e_types[key] = (src, rel, dst)
#         else:  # Link prediction:
#             raise NotImplementedError

#         # Extract node information:
#         mapping_dict = {}  # Maps global node indices to local ones.
#         x_dict = defaultdict(list)
#         num_nodes_dict: Dict[str, int] = defaultdict(lambda: 0)
#         with open(self.raw_paths[1], 'r') as f:  # `node.dat`
#             xs = [v.split('\t') for v in f.read().split('\n')[:-1]]
#         for x in xs:
#             n_id, n_type = int(x[0]), n_types[int(x[2])]
#             mapping_dict[n_id] = num_nodes_dict[n_type]
#             num_nodes_dict[n_type] += 1
#             if len(x) >= 4:  # Extract features (in case they are given).
#                 x_dict[n_type].append([float(v) for v in x[3].split(',')])
#         for n_type in n_types.values():
#             if len(x_dict[n_type]) == 0:
#                 data[n_type].num_nodes = num_nodes_dict[n_type]
#             else:
#                 data[n_type].x = torch.tensor(x_dict[n_type])

#         edge_index_dict = defaultdict(list)
#         edge_weight_dict = defaultdict(list)
#         with open(self.raw_paths[2], 'r') as f:  # `link.dat`
#             edges = [v.split('\t') for v in f.read().split('\n')[:-1]]
#         for src, dst, rel, weight in edges:
#             e_type = e_types[int(rel)]
#             src, dst = mapping_dict[int(src)], mapping_dict[int(dst)]
#             edge_index_dict[e_type].append([src, dst])
#             edge_weight_dict[e_type].append(float(weight))
#         for e_type in e_types.values():
#             edge_index = torch.tensor(edge_index_dict[e_type])
#             edge_weight = torch.tensor(edge_weight_dict[e_type])
#             data[e_type].edge_index = edge_index.t().contiguous()
#             # Only add "weighted" edgel to the graph:
#             if not torch.allclose(edge_weight, torch.ones_like(edge_weight)):
#                 data[e_type].edge_weight = edge_weight

#         # Node classification:
#         if self.name in ['acm', 'dblp', 'freebase', 'imdb']:
#             with open(self.raw_paths[3], 'r') as f:  # `label.dat`
#                 train_ys = [v.split('\t') for v in f.read().split('\n')[:-1]]
#             with open(self.raw_paths[4], 'r') as f:  # `label.dat.test`
#                 test_ys = [v.split('\t') for v in f.read().split('\n')[:-1]]
#             for y in train_ys:
#                 n_id, n_type = mapping_dict[int(y[0])], n_types[int(y[2])]

#                 if not hasattr(data[n_type], 'y'):
#                     num_nodes = data[n_type].num_nodes
#                     if self.name in ['imdb']:  # multi-label
#                         data[n_type].y = torch.zeros((num_nodes, num_classes))
#                     else:
#                         data[n_type].y = torch.full((num_nodes, ), -1).long()
#                     data[n_type].train_mask = torch.zeros(num_nodes).bool()
#                     data[n_type].test_mask = torch.zeros(num_nodes).bool()

#                 if data[n_type].y.dim() > 1:  # multi-label
#                     for v in y[3].split(','):
#                         data[n_type].y[n_id, int(v)] = 1
#                 else:
#                     data[n_type].y[n_id] = int(y[3])
#                 data[n_type].train_mask[n_id] = True
#             for y in test_ys:
#                 n_id, n_type = mapping_dict[int(y[0])], n_types[int(y[2])]
#                 if data[n_type].y.dim() > 1:  # multi-label
#                     for v in y[3].split(','):
#                         data[n_type].y[n_id, int(v)] = 1
#                 else:
#                     data[n_type].y[n_id] = int(y[3])
#                 data[n_type].test_mask[n_id] = True

#         else:  # Link prediction:
#             raise NotImplementedError

#         if self.pre_transform is not None:
#             data = self.pre_transform(data)

#         self.save([data], self.processed_paths[0])

#     def __repr__(self) -> str:
#         return f'{self.names[self.name]}()'
