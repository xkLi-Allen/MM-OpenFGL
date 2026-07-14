import copy
import torch
import numpy as np
from torch_geometric.utils import to_scipy_sparse_matrix, to_networkx
from torch_geometric.data import Data
from sknetwork.clustering import Louvain
import sys
from sklearn.cluster import KMeans
import pymetis as metis
import torch_geometric.utils
from tqdm import tqdm
import torch_geometric
from sklearn.preprocessing import StandardScaler,normalize
from sklearn.metrics.pairwise import cosine_similarity,rbf_kernel
from collections import Counter, defaultdict
import random
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors
from typing import Optional, Tuple

def get_subgraph_pyg_data(global_dataset, node_list):
    """
    Extract a subgraph from the global dataset given a list of node indices.

    Args:
        global_dataset (Data): The global graph dataset.
        node_list (list): List of node indices to include in the subgraph.

    Returns:
        Data: The subgraph containing the specified nodes and their edges.
    """
    global_edge_index = global_dataset.edge_index
    node_id_set = set(node_list)
    global_id_to_local_id = {}
    local_id_to_global_id = {}
    local_edge_list = []
    for local_id, global_id in enumerate(node_list):
        global_id_to_local_id[global_id] = local_id
        local_id_to_global_id[local_id] = global_id
        
    for edge_id in tqdm(range(global_edge_index.shape[1]), desc="Processing Edge Mapping"):
        src = global_edge_index[0, edge_id].item()
        tgt = global_edge_index[1, edge_id].item()
        if src in node_id_set and tgt in node_id_set:
            local_id_src = global_id_to_local_id[src]
            local_id_tgt = global_id_to_local_id[tgt]
            local_edge_list.append((local_id_src, local_id_tgt))
            
    local_edge_index = torch.tensor(local_edge_list).T

    local_subgraph = Data(x=global_dataset.x[node_list], edge_index=local_edge_index, y=global_dataset.y[node_list])
    local_subgraph.global_map = local_id_to_global_id
    
    if hasattr(global_dataset, "num_classes"):
        local_subgraph.num_global_classes = global_dataset.num_classes
    else:
        local_subgraph.num_global_classes = global_dataset.num_global_classes
    if hasattr(global_dataset, "v_dim"):
        local_subgraph.v_dim = global_dataset.v_dim
    if hasattr(global_dataset, "t_dim"):
        local_subgraph.t_dim = global_dataset.t_dim

    return local_subgraph



def graph_fl_cross_domain(args, global_dataset):
    print("Conducting graph-fl cross domain simulation...")
    local_data = []
    for client_id in range(args.num_clients):
        local_graphs = global_dataset[client_id] # list(InMemoryDataset) -> InMemoryDataset
        local_graphs.num_global_classes = global_dataset[client_id].num_classes
        local_data.append(local_graphs)
    return local_data



def graph_fl_label_skew(args, global_dataset, shuffle=True):
    """
    Simulate cross-domain federated learning for graph data.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (list): List of global graph datasets for each client.

    Returns:
        list: List of local graph datasets for each client.
    """
    print("Conducting graph-fl label skew simulation...")
    
    graph_labels = global_dataset.y.numpy()
    num_clients = args.num_clients
    alpha = args.dirichlet_alpha
    unique_labels, label_counts = np.unique(graph_labels, return_counts=True)
    
    
    print(f"num_classes: {len(unique_labels)}")
    print(f"global label distribution: {label_counts}")
       
    min_size = 0
    K = len(unique_labels)
    N = graph_labels.shape[0]

    try_cnt = 0
    while min_size < args.least_samples:
        if try_cnt > args.dirichlet_try_cnt:
            print(f"Client data size does not meet the minimum requirement {args.least_samples}. Try 'args.dirichlet_alpha' larger than {args.dirichlet_alpha} /  'args.try_cnt' larger than {args.try_cnt} / 'args.least_sampes' lower than {args.least_samples}.")
            sys.exit(0)
            
        client_indices = [[] for _ in range(num_clients)]
        for k in range(K):
            idx_k = np.where(graph_labels == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = np.array([p*(len(idx_j)<N/num_clients) for p,idx_j in zip(proportions,client_indices)])
            proportions = proportions/proportions.sum()
            proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
            client_indices = [idx_j + idx.tolist() for idx_j,idx in zip(client_indices,np.split(idx_k,proportions))]
            min_size = min([len(idx_j) for idx_j in client_indices])
        try_cnt += 1
   
    local_data = []
    client_label_counts = [[0] * K for _ in range(args.num_clients)]
    for client_id in range(args.num_clients):
        for class_i in range(K):
            client_label_counts[client_id][class_i] = (graph_labels[client_indices[client_id]] == class_i).sum()
        
        list.sort(client_indices[client_id])
        
        local_id_to_global_id = {}
        for local_id, global_id in enumerate(client_indices[client_id]):
            local_id_to_global_id[local_id] = global_id
        
        local_graphs = global_dataset.copy(client_indices[client_id]) # InMemoryDataset -> deep-copy subset
        local_graphs.num_global_classes = global_dataset.num_classes
        local_graphs.global_map = local_id_to_global_id
        local_data.append(local_graphs)
    
    print(f"label_counts:\n{np.array(client_label_counts)}")
    return local_data
    
    
def graph_fl_topology_skew(args, global_dataset, shuffle=True):
    """
    Simulate topology skew in federated learning for graph data.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.
        shuffle (bool, optional): If True, shuffle the dataset. Defaults to True.

    Returns:
        list: List of local graph datasets for each client with topology skew.
    """
    print("Conducting graph-fl topology skew simulation...")
    
    graph_labels = global_dataset.y.numpy()
    num_clients = args.num_clients
    alpha = args.dirichlet_alpha
    unique_labels, label_counts = np.unique(graph_labels, return_counts=True)
    
    
    print(f"num_classes: {len(unique_labels)}")
    print(f"global label distribution: {label_counts}")
       
    min_size = 0
    K = len(unique_labels)
    N = graph_labels.shape[0]
    client_indices = [[] for _ in range(num_clients)]
    
    d_list = []
    for graph_id, data in enumerate(global_dataset):
        deg = torch_geometric.utils.degree(data.edge_index[1], num_nodes=data.num_nodes)
        
        d_list.append((graph_id, deg.mean()))
    
    d_list.sort(key= lambda x: x[1])
    
    segment_len = len(d_list) // num_clients
    for client_id in range(num_clients):
        left = client_id * segment_len
        right = segment_len * (client_id + 1)
        if client_id == num_clients - 1:
            right = len(d_list)
        
        segment = d_list[left : right]
        client_indices[client_id] = [x[0] for x in segment]
    
    assert sum([len(x) for x in client_indices]) == N
    
    local_data = []
    client_label_counts = [[0] * K for _ in range(args.num_clients)]
    for client_id in range(args.num_clients):
        for class_i in range(K):
            client_label_counts[client_id][class_i] = (graph_labels[client_indices[client_id]] == class_i).sum()
        
        list.sort(client_indices[client_id])
        
        local_id_to_global_id = {}
        for local_id, global_id in enumerate(client_indices[client_id]):
            local_id_to_global_id[local_id] = global_id
        
        local_graphs = global_dataset.copy(client_indices[client_id]) # InMemoryDataset -> deep-copy subset
        local_graphs.num_global_classes = global_dataset.num_classes
        local_graphs.global_map = local_id_to_global_id
        local_data.append(local_graphs)
    
    print(f"label_counts:\n{np.array(client_label_counts)}")
    return local_data
    
    
    
    
    
  
def graph_fl_feature_skew(args, global_dataset, shuffle=True):
    """
    Simulate feature skew in federated learning for graph data.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.
        shuffle (bool, optional): If True, shuffle the dataset. Defaults to True.

    Returns:
        list: List of local graph datasets for each client with feature skew.
    """
    print("Conducting graph-fl feature skew simulation...")
    
    graph_labels = global_dataset.y.numpy()
    num_clients = args.num_clients
    alpha = args.dirichlet_alpha
    unique_labels, label_counts = np.unique(graph_labels, return_counts=True)
    
    
    print(f"num_classes: {len(unique_labels)}")
    print(f"global label distribution: {label_counts}")
       
    min_size = 0
    K = len(unique_labels)
    N = graph_labels.shape[0]
    client_indices = [[] for _ in range(num_clients)]
    
    f_list = []
    for graph_id, data in enumerate(global_dataset):
        avg_feature = data.x.mean()
        f_list.append((graph_id, avg_feature))
        # deg = torch_geometric.utils.degree(data.edge_index[1], num_nodes=data.num_nodes)
        # f_list.append((graph_id, deg.mean()))
    
    f_list.sort(key= lambda x: x[1])
    
    segment_len = len(f_list) // num_clients
    for client_id in range(num_clients):
        left = client_id * segment_len
        right = segment_len * (client_id + 1)
        if client_id == num_clients - 1:
            right = len(f_list)
        
        segment = f_list[left : right]
        client_indices[client_id] = [x[0] for x in segment]
    
    assert sum([len(x) for x in client_indices]) == N
    
    local_data = []
    client_label_counts = [[0] * K for _ in range(args.num_clients)]
    for client_id in range(args.num_clients):
        for class_i in range(K):
            client_label_counts[client_id][class_i] = (graph_labels[client_indices[client_id]] == class_i).sum()
        
        list.sort(client_indices[client_id])
        
        local_id_to_global_id = {}
        for local_id, global_id in enumerate(client_indices[client_id]):
            local_id_to_global_id[local_id] = global_id
        
        local_graphs = global_dataset.copy(client_indices[client_id]) # InMemoryDataset -> deep-copy subset
        local_graphs.num_global_classes = global_dataset.num_classes
        local_graphs.global_map = local_id_to_global_id
        local_data.append(local_graphs)
    
    print(f"label_counts:\n{np.array(client_label_counts)}")
    return local_data 
    
    
    
    
    
def subgraph_fl_label_skew(args, global_dataset, shuffle=True):
    """
    Simulate label skew in federated learning for subgraphs.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (list): List of global graph datasets.
        shuffle (bool, optional): If True, shuffle the dataset. Defaults to True.

    Returns:
        list: List of local subgraph datasets for each client with label skew.
    """
    print("Conducting subgraph-fl label skew simulation...")
    node_labels = global_dataset[0].y.numpy()
    num_clients = args.num_clients
    alpha = args.dirichlet_alpha
    unique_labels, label_counts = np.unique(node_labels, return_counts=True)
    
    print(f"num_classes: {len(unique_labels)}")
    print(f"global label distribution: {label_counts}")
       
    min_size = 0
    K = len(unique_labels)
    N = node_labels.shape[0]

    try_cnt = 0
    while min_size < args.least_samples:
        if try_cnt > args.dirichlet_try_cnt:
            print(f"Client data size does not meet the minimum requirement {args.least_samples}. Try 'args.dirichlet_alpha' larger than {args.dirichlet_alpha} /  'args.try_cnt' larger than {args.try_cnt} / 'args.least_sampes' lower than {args.least_samples}.")
            sys.exit(0)
            
        client_indices = [[] for _ in range(num_clients)]
        for k in range(K):
            idx_k = np.where(node_labels == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = np.array([p*(len(idx_j)<N/num_clients) for p,idx_j in zip(proportions,client_indices)])
            proportions = proportions/proportions.sum()
            proportions = (np.cumsum(proportions)*len(idx_k)).astype(int)[:-1]
            client_indices = [idx_j + idx.tolist() for idx_j,idx in zip(client_indices,np.split(idx_k,proportions))]
            min_size = min([len(idx_j) for idx_j in client_indices])
        try_cnt += 1
   
    
    local_data = []
    client_label_counts = [[0] * K for _ in range(args.num_clients)]
    for client_id in range(args.num_clients):
        for class_i in range(K):
            client_label_counts[client_id][class_i] = (node_labels[client_indices[client_id]] == class_i).sum()
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_indices[client_id])
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)
    print(f"label_counts:\n{np.array(client_label_counts)}")
    return local_data


def subgraph_fl_louvain_plus(args, global_dataset):
    """
    Simulate subgraph federated learning using the Louvain+ method.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local subgraph datasets for each client using Louvain+ method.
    """
    print("Conducting subgraph-fl louvain+ simulation...")
    louvain = Louvain(modularity='newman', resolution=args.louvain_resolution, return_aggregate=True) # resolution 越大产生的社区越多, 社区粒度越小
    adj_csr = to_scipy_sparse_matrix(global_dataset[0].edge_index)
    fit_result = louvain.fit_predict(adj_csr)
    communities = {}
    for node_id, com_id in enumerate(fit_result):
        if com_id not in communities:
            communities[com_id] = {"nodes":[], "num_nodes":0, "label_distribution":[0] * global_dataset.num_classes}
        communities[com_id]["nodes"].append(node_id)
        
    for com_id in communities.keys():
        communities[com_id]["num_nodes"] = len(communities[com_id]["nodes"])
        for node in communities[com_id]["nodes"]:
            label = copy.deepcopy(global_dataset[0].y[node])
            communities[com_id]["label_distribution"][label] += 1

    num_communities = len(communities)
    clustering_data = np.zeros(shape=(num_communities, global_dataset.num_classes))
    for com_id in communities.keys():
        for class_i in range(global_dataset.num_classes):
            clustering_data[com_id][class_i] = communities[com_id]["label_distribution"][class_i]
        clustering_data[com_id, :] /= clustering_data[com_id, :].sum()

    kmeans = KMeans(n_clusters=args.num_clients)
    kmeans.fit(clustering_data)

    clustering_labels = kmeans.labels_

    client_indices = {client_id: [] for client_id in range(args.num_clients)}
    
    for com_id in range(num_communities):
        client_indices[clustering_labels[com_id]] += communities[com_id]["nodes"]
    
    
      
    local_data = []
    for client_id in range(args.num_clients):
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_indices[client_id])
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)

    return local_data


def subgraph_fl_metis_plus(args, global_dataset):
    """
    Simulate subgraph federated learning using the Metis+ method.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local subgraph datasets for each client using Metis+ method.
    """
    print("Conducting subgraph-fl metis+ simulation...")
    graph_nx = to_networkx(global_dataset[0], to_undirected=True)
    communities = {com_id: {"nodes":[], "num_nodes":0, "label_distribution":[0] * global_dataset.num_classes} 
                            for com_id in range(args.metis_num_coms)}
    n_cuts, membership = metis.part_graph(args.metis_num_coms, graph_nx)
    for com_id in range(args.metis_num_coms):
        com_indices = np.where(np.array(membership) == com_id)[0]
        com_indices = list(com_indices)
        communities[com_id]["nodes"] = com_indices
        communities[com_id]["num_nodes"] = len(com_indices)
        for node in communities[com_id]["nodes"]:
            label = copy.deepcopy(global_dataset[0].y[node])
            communities[com_id]["label_distribution"][label] += 1
    
    num_communities = len(communities)
    clustering_data = np.zeros(shape=(num_communities, global_dataset.num_classes))
    for com_id in communities.keys():
        for class_i in range(global_dataset.num_classes):
            clustering_data[com_id][class_i] = communities[com_id]["label_distribution"][class_i]
        clustering_data[com_id, :] /= clustering_data[com_id, :].sum()

    kmeans = KMeans(n_clusters=args.num_clients)
    kmeans.fit(clustering_data)

    clustering_labels = kmeans.labels_

    client_indices = {client_id: [] for client_id in range(args.num_clients)}
    
    for com_id in range(num_communities):
        client_indices[clustering_labels[com_id]] += communities[com_id]["nodes"]
    
    local_data = []
    for client_id in range(args.num_clients):
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_indices[client_id])
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)
    
    return local_data
    
    

def subgraph_fl_metis(args, global_dataset):
    """
    Simulate subgraph federated learning using the Metis method.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local subgraph datasets for each client using Metis method.
    """
    print("Conducting subgraph-fl metis simulation...")
    graph_nx = to_networkx(global_dataset, to_undirected=True)
    n_cuts, membership = metis.part_graph(args.num_clients, graph_nx)
    
    client_indices = [None] * args.num_clients
    for client_id in range(args.num_clients):
        client_indices[client_id] = np.where(np.array(membership) == client_id)[0].tolist()
        
    local_data = []
    
    for client_id in range(args.num_clients):
        local_subgraph = get_subgraph_pyg_data(global_dataset, client_indices[client_id])
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)
    
    return local_data
    
    

def subgraph_fl_louvain(args, global_dataset):
    """
    Simulate subgraph federated learning using the Louvain method.

    Args:
        args (Namespace): Arguments containing model and training configurations.
        global_dataset (Data): The global graph dataset.

    Returns:
        list: List of local subgraph datasets for each client using Louvain method.
    """
    print("Conducting subgraph-fl louvain simulation...")
    louvain = Louvain(modularity='newman', resolution=args.louvain_resolution, return_aggregate=True)
    num_nodes = global_dataset.x.shape[0]
    # print(max(global_dataset.edge_index[0]), max(global_dataset.edge_index[1]))
    adj_csr = to_scipy_sparse_matrix(global_dataset.edge_index,num_nodes=num_nodes)
    
    fit_result = louvain.fit_predict(adj_csr)
    partition = {}
    for node_id, com_id in enumerate(fit_result):
        partition[node_id] = int(com_id)
        

    groups = []

    for key in partition.keys():
        if partition[key] not in groups:
            groups.append(partition[key])
    # print(groups)
    partition_groups = {group_i: [] for group_i in groups}

    for key in partition.keys():
        partition_groups[partition[key]].append(key)

    group_len_max = num_nodes // args.num_clients - args.louvain_delta
    for group_i in groups:
        while len(partition_groups[group_i]) > group_len_max:
            long_group = list.copy(partition_groups[group_i])
            partition_groups[group_i] = list.copy(long_group[:group_len_max])
            new_grp_i = max(groups) + 1
            groups.append(new_grp_i)
            partition_groups[new_grp_i] = long_group[group_len_max:]
    # print(groups)

    len_list = []
    for group_i in groups:
        len_list.append(len(partition_groups[group_i]))

    len_dict = {}

    for i in range(len(groups)):
        len_dict[groups[i]] = len_list[i]
    sort_len_dict = {
        k: v
        for k, v in sorted(len_dict.items(), key=lambda item: item[1], reverse=True)
    }

    owner_node_ids = {owner_id: [] for owner_id in range(args.num_clients)}

    owner_nodes_len = num_nodes // args.num_clients
    owner_list = [i for i in range(args.num_clients)]
    owner_ind = 0

    give_up = 1000

    for group_i in sort_len_dict.keys():
        while (
            len(owner_list) >= 2
            and len(owner_node_ids[owner_list[owner_ind]]) >= owner_nodes_len
        ):
            owner_list.remove(owner_list[owner_ind])
            owner_ind = owner_ind % len(owner_list)
        cnt = 0
        while (
            len(owner_node_ids[owner_list[owner_ind]]) +
                len(partition_groups[group_i])
            >= owner_nodes_len + args.louvain_delta
        ):
            owner_ind = (owner_ind + 1) % len(owner_list)
            cnt += 1
            if cnt > give_up:
                cnt = 0
                min_v = 1e15
                for i in range(len(owner_list)):
                    if len(owner_node_ids[owner_list[owner_ind]]) < min_v:
                        min_v = len(owner_node_ids[owner_list[owner_ind]])
                        owner_ind = i
                break

        owner_node_ids[owner_list[owner_ind]] += partition_groups[group_i]


    local_data = []
    for client_id in range(args.num_clients):
        # print(max(owner_node_ids[client_id]))
        local_subgraph = get_subgraph_pyg_data(global_dataset, owner_node_ids[client_id])
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)

    return local_data


import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.decomposition import PCA

def balanced_sbm_partition( args,data, intra_prob=0.01, inter_prob=0.0001):
    """平衡SBM划分与图结构生成"""
    n_blocks = args.num_clients

    x = data.x.numpy() if hasattr(data.x, 'numpy') else data.x
    y = data.y.numpy() if hasattr(data.y, 'numpy') else data.y

    balanced_blocks = balanced_partition(y, n_blocks, seed=args.seed)

    p = compute_p_matrix_from_features(data, balanced_blocks)
    edge_index = generate_sbm_edge_index(args,y,balanced_blocks, p_matrix=p,intra_prob=intra_prob, inter_prob=inter_prob)
    data.edge_index = edge_index
    local_data = []
    for block_id in range(n_blocks):
        node_indices = np.where(balanced_blocks == block_id)[0].tolist()
        local_subgraph = get_subgraph_pyg_data(data, node_indices)
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)

    return local_data, balanced_blocks

def balanced_rdpg_partition(args,data, pca_dim=1024):
    """平衡RDPG划分与图结构生成"""
    n_blocks = args.num_clients
    x = data.x.numpy() if hasattr(data.x, 'numpy') else data.x
    y = data.y.numpy() if hasattr(data.y, 'numpy') else data.y
    N, D = x.shape
    embedding_dim = min(pca_dim, D)
    rng = np.random.default_rng(seed=args.seed)
    # 降维获取嵌入
    pca = PCA(n_components=embedding_dim)
    Z = pca.fit_transform(x)
    if embedding_dim < pca_dim:
        pad = rng.normal(scale=0.1, size=(N, pca_dim - embedding_dim))
        Z = np.concatenate([Z, pad], axis=1)
    
    # 平衡调整
    # balanced_blocks = balanced_partition(initial_blocks, y, n_blocks)
    balanced_blocks = balanced_partition(y, n_blocks, seed=args.seed)
    # 生成RDPG图结构

    edge_index = generate_rdpg_edge_index(Z,top_k=80,labels=y)
    data.edge_index = edge_index
    local_data = []
    for block_id in range(n_blocks):
        node_indices = np.where(balanced_blocks == block_id)[0].tolist()
        local_subgraph = get_subgraph_pyg_data(data, node_indices)
        if local_subgraph.edge_index.dim() == 1:
            local_subgraph.edge_index, _ = torch_geometric.utils.add_random_edge(local_subgraph.edge_index.view(2,-1))
        local_data.append(local_subgraph)

    return local_data, balanced_blocks
    
def balanced_partition(y, k, seed=None):
    """
    将节点按标签分成 k 个分区，尽量保证每个分区内各标签数量均衡。
    参数:
      y: (N,) 标签向量（numpy 或 torch）
      k: 分区数量
      seed: 随机种子
    返回:
      blocks: (N,) int 数组，值在 [0,k-1]
    """
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)
    rng = np.random.default_rng(seed)
    y = to_numpy(y)
    labels = np.unique(y)
    blocks_lists = [[] for _ in range(k)]

    for lab in labels:
        idx = np.where(y == lab)[0].tolist()
        rng.shuffle(idx)
        parts = np.array_split(idx, k)  # 返回 k 个子数组，长度尽量均等
        for i, part in enumerate(parts):
            if len(part) > 0:
                blocks_lists[i].extend(part.tolist())

    # 如果想进一步平衡每个分区的整体大小，可以对 blocks_lists 做再平衡（可选）。
    # 这里直接把聚合结果转为 assignment
    N = len(y)
    blocks = np.empty(N, dtype=int)
    for i, nodes in enumerate(blocks_lists):
        if len(nodes) > 0:
            blocks[nodes] = i
    return blocks

def calculate_label_distribution(n_blocks,blocks, labels):

    distribution = np.zeros((n_blocks, len(np.unique(labels))))
    for block_id in range(n_blocks):
        mask = blocks == block_id
        block_labels = labels[mask]
        label_counts = Counter(block_labels)
        for label, count in label_counts.items():
            distribution[block_id, label] = count
    return distribution


def generate_sbm_edge_index(args,y,blocks, p_matrix=None, intra_prob=0.6, inter_prob=0.05,
                            undirected=True, self_loops=False):
    """
    基于 blocks 生成 SBM 的 edge_index。
    参数:
      blocks: (N,) int 数组，节点对应的分区 id
      p_matrix: (k,k) 自定义概率矩阵（可为 None，使用 p_in/p_out 构造对角大于非对角的矩阵）
      p_in: 对角（块内）概率（当 p_matrix=None 时使用）
      p_out: 块间概率（当 p_matrix=None 时使用）
      undirected: 是否生成无向图（返回的 edge_index 同时包含 (i,j) 和 (j,i)）
      self_loops: 是否允许自环
      seed: 随机种子
    返回:
      edge_index: torch.LongTensor shape (2, E)
    """
    rng = np.random.default_rng(args.seed)
    blocks = np.asarray(blocks)
    N = len(blocks)
    k = int(blocks.max()) + 1

    if p_matrix is None:
        P = np.full((k, k), inter_prob, dtype=float)
        np.fill_diagonal(P, intra_prob)
    else:
        P = np.asarray(p_matrix, dtype=float)
        assert P.shape == (k, k)

    if undirected:
        # 保证对称
        P = (P + P.T) / 2.0

    block_indices = [np.where(blocks == i)[0] for i in range(k)]
    rows = []
    cols = []

    # 为效率使用按块向量化：对每一对块 (a,b) 采样连接
    # 注意：若 N 很大，这里可能消耗较多内存；可按块对分批处理
    for a in range(k):
        nodes = block_indices[a]
        na = nodes.size
        if na == 0:
            continue
        # 基准块内概率
        p_aa = float(P[a, a])
        # 计算同标签与不同标签概率
        p_same = float(min(1.0, p_aa * 1.5))
        p_diff = float(min(1.0, p_aa * 0.5))

        # 如果块内只有 1 个节点，只有自环可能
        if na == 1:
            if self_loops and rng.random() < p_same:
                i = int(nodes[0]); rows.append(i); cols.append(i)
            continue

        # 依据标签分组
        # map label -> indices in this block
        labels_in_block = {}
        for idx in nodes:
            lab = y[int(idx)]
            labels_in_block.setdefault(lab, []).append(int(idx))

        # 同标签对采样
        for lab, idx_list in labels_in_block.items():
            m = len(idx_list)
            if m <= 1:
                # 单节点标签：可能产生自环 (若允许)
                if m == 1 and self_loops and rng.random() < p_same:
                    i = idx_list[0]; rows.append(i); cols.append(i)
                continue
            # total possible pairs
            total_pairs = m * (m - 1) // 2
            expected = int(round(total_pairs * p_same))
            if expected <= 0:
                # 少量随机尝试保障可能性
                tries = min(500, total_pairs)
                for _ in range(tries):
                    i_idx = rng.integers(0, m); j_idx = rng.integers(0, m)
                    if i_idx == j_idx: continue
                    if i_idx > j_idx: i_idx, j_idx = j_idx, i_idx
                    if rng.random() < p_same:
                        i = idx_list[i_idx]; j = idx_list[j_idx]
                        rows.append(i); cols.append(j)
                        if undirected and i != j:
                            rows.append(j); cols.append(i)
            elif expected >= total_pairs * 0.8:
                # 接近满采样：对所有上三角对进行 bernoulli 采样
                for i_idx in range(m):
                    start = 0 if self_loops else i_idx + 1
                    for j_idx in range(start, m):
                        if rng.random() < p_same:
                            i = idx_list[i_idx]; j = idx_list[j_idx]
                            rows.append(i); cols.append(j)
                            if undirected and i != j:
                                rows.append(j); cols.append(i)
            else:
                # 抽样 expected 个对（近似无放回）
                chosen = set()
                max_tries = expected * 10 + 1000
                tries = 0
                while len(chosen) < expected and tries < max_tries:
                    i_idx = rng.integers(0, m); j_idx = rng.integers(0, m)
                    if i_idx == j_idx: 
                        tries += 1; continue
                    if i_idx > j_idx: i_idx, j_idx = j_idx, i_idx
                    code = i_idx * m + j_idx
                    if code in chosen:
                        tries += 1; continue
                    if rng.random() < p_same:
                        chosen.add(code)
                    tries += 1
                for code in chosen:
                    i_idx = code // m; j_idx = code % m
                    i = idx_list[i_idx]; j = idx_list[j_idx]
                    rows.append(i); cols.append(j)
                    if undirected and i != j:
                        rows.append(j); cols.append(i)

        # 跨标签对（block 内部不同标签）采样
        lab_items = list(labels_in_block.items())
        L = len(lab_items)
        if L <= 1:
            continue
        # 遍历标签对 l1 < l2
        for i_lab in range(L):
            lab_i, idx_i = lab_items[i_lab]
            ni = len(idx_i)
            if ni == 0: continue
            for j_lab in range(i_lab + 1, L):
                lab_j, idx_j = lab_items[j_lab]
                nj = len(idx_j)
                if nj == 0: continue
                total_pairs = ni * nj
                expected = int(round(total_pairs * p_diff))
                if expected <= 0:
                    # 少量随机尝试
                    tries = min(500, total_pairs)
                    for _ in range(tries):
                        ii = rng.integers(0, ni); jj = rng.integers(0, nj)
                        if rng.random() < p_diff:
                            a = idx_i[ii]; b = idx_j[jj]
                            rows.append(a); cols.append(b)
                            if undirected:
                                rows.append(b); cols.append(a)
                elif expected >= total_pairs * 0.8:
                    # 全对逐个采样
                    for ii in range(ni):
                        for jj in range(nj):
                            if rng.random() < p_diff:
                                a = idx_i[ii]; b = idx_j[jj]
                                rows.append(a); cols.append(b)
                                if undirected:
                                    rows.append(b); cols.append(a)
                else:
                    chosen = set()
                    max_tries = expected * 10 + 1000
                    tries = 0
                    while len(chosen) < expected and tries < max_tries:
                        ii = rng.integers(0, ni); jj = rng.integers(0, nj)
                        code = ii * nj + jj
                        if code in chosen:
                            tries += 1; continue
                        if rng.random() < p_diff:
                            chosen.add(code)
                        tries += 1
                    for code in chosen:
                        ii = code // nj; jj = code % nj
                        a = idx_i[ii]; b = idx_j[jj]
                        rows.append(a); cols.append(b)
                        if undirected:
                            rows.append(b); cols.append(a)

    # 处理块间 (a != b)
    for a in range(k):
        nodes_a = block_indices[a]
        if nodes_a.size == 0: continue
        for b in range(a+1, k) if undirected else range(k):
            if a == b: continue
            nodes_b = block_indices[b]
            if nodes_b.size == 0: continue
            p_ab = float(P[a, b])
            if p_ab <= 0:
                continue
            na = nodes_a.size; nb = nodes_b.size
            total_pairs = na * nb
            expected = int(round(total_pairs * p_ab))
            if expected <= 0:
                tries = min(1000, total_pairs)
                for _ in range(tries):
                    ii = rng.integers(0, na); jj = rng.integers(0, nb)
                    if rng.random() < p_ab:
                        i = int(nodes_a[ii]); j = int(nodes_b[jj])
                        rows.append(i); cols.append(j)
                        if undirected:
                            rows.append(j); cols.append(i)
            elif expected >= total_pairs * 0.8:
                # 逐对采样
                for ii in range(na):
                    for jj in range(nb):
                        if rng.random() < p_ab:
                            i = int(nodes_a[ii]); j = int(nodes_b[jj])
                            rows.append(i); cols.append(j)
                            if undirected:
                                rows.append(j); cols.append(i)
            else:
                chosen = set()
                max_tries = expected * 10 + 1000
                tries = 0
                while len(chosen) < expected and tries < max_tries:
                    ii = rng.integers(0, na); jj = rng.integers(0, nb)
                    code = ii * nb + jj
                    if code in chosen:
                        tries += 1; continue
                    if rng.random() < p_ab:
                        chosen.add(code)
                    tries += 1
                for code in chosen:
                    ii = code // nb; jj = code % nb
                    i = int(nodes_a[ii]); j = int(nodes_b[jj])
                    rows.append(i); cols.append(j)
                    if undirected:
                        rows.append(j); cols.append(i)

    if len(rows) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    else:
        edge_index = torch.tensor([rows, cols], dtype=torch.long)
    return edge_index

def generate_rdpg_edge_index(
    Z,
    top_k: int = 100,
    labels: np.ndarray = None,
    sigmoid_scale: float = 1.0,
    undirected: bool = True,
    self_loops: bool = False,
    seed: int = None,
    enforce_avg_deg: float = None,
    candidate_multiplier: float = 1.0,
) -> torch.LongTensor:
    """
    Build RDPG edges via ANN candidates.

    Workflow:
      1. For each node i, get candidate set via ANN (size = top_k * candidate_multiplier)
      2. Compute dot = Z[i] @ Z[candidates]. For cosine-like behaviour, you can L2-normalize Z before.
      3. p = sigmoid(dot / sigmoid_scale). Optionally boost p for same-label pairs.
      4. Bernoulli sample edges; for undirected only accept j > i to keep uniqueness.
      5. Optionally downsample unique edges to match enforce_avg_deg (approximate).

    Parameters:
      Z: (N,d) numpy or torch
      top_k: target neighbor count per node (ANN step)
      sigmoid_scale: larger => probabilities shrunk
      sparsify_threshold: skip pairs with p < threshold
      undirected/self_loops: control graph type
      enforce_avg_deg: if provided, try to downsample unique undirected edges to achieve approx avg degree
      candidate_multiplier: use more candidates than top_k to increase recall
      same_label_boost: if provided (>1), multiply p by same_label_boost when labels[i]==labels[j]
      labels: (N,) array required if same_label_boost is not None

    Returns:
      edge_index: torch.LongTensor shape (2, E) with directed edges (if undirected both directions included)
    """
    rng = np.random.default_rng(seed)
    Z_np = to_numpy(Z)
    N = Z_np.shape[0]
    # normalize Z for cosine-like behavior
    eps = 1e-6
    norms = np.linalg.norm(Z_np, axis=1, keepdims=True)
    norms[norms < eps] = 1.0
    Z_norm = Z_np / norms

    candidate_k = min(max(1, int(top_k * candidate_multiplier)), N - 1)
    inds, _ = ANN_query(Z_norm, top_k=candidate_k, metric="cosine", include_self=False)

    unique_pairs = set()
    # iterate nodes
    for i in range(N):
        candidates = inds[i]
        # filter invalid padding
        candidates = candidates[candidates >= 0]
        if candidates.size == 0:
            continue
        zi = Z_norm[i]
        # vectorized dot products
        cand_vecs = Z_norm[candidates]  # (m, d)
        # cosine similarity dots
        dots = (cand_vecs @ zi) / (np.linalg.norm(cand_vecs, axis=1) * np.linalg.norm(zi) + eps)
        probs = sigmoid(dots / float(sigmoid_scale))

        lab_i = labels[i]
        # boost probabilities for same-label candidates
        same_mask = (labels[candidates] == lab_i)
        if same_mask.any():
            probs[same_mask] = np.clip(probs[same_mask] * 2.0, 0.0, 1.0)
            probs[~same_mask] = np.clip(probs[~same_mask] * 0.5, 0.0, 1.0)
        # sample
        for j, p in zip(candidates.tolist(), probs.tolist()):
            if not self_loops and j == i:
                continue
            # for undirected, keep only j>i to avoid duplicates
            if undirected and j < i:
                continue
            if rng.random() < p:
                if undirected:
                    a, b = (i, j) if i <= j else (j, i)
                    unique_pairs.add((int(a), int(b)))
                else:
                    unique_pairs.add((int(i), int(j)))

    # build final directed edge list
    final_edges = []
    if undirected:
        for a, b in unique_pairs:
            if a == b:
                final_edges.append((a, b))
            else:
                final_edges.append((a, b)); final_edges.append((b, a))
    else:
        final_edges = list(unique_pairs)

    # enforce average degree by downsampling unique undirected edges if requested
    if enforce_avg_deg is not None and undirected:
        uniq = list(unique_pairs)
        desired_unique = int(round(N * enforce_avg_deg / 2.0))
        if len(uniq) > desired_unique:
            sampled_idx = rng.choice(len(uniq), size=desired_unique, replace=False)
            sampled_set = set(uniq[i] for i in sampled_idx)
            final_edges = []
            for a, b in sampled_set:
                if a == b:
                    final_edges.append((a, b))
                else:
                    final_edges.append((a, b)); final_edges.append((b, a))

    if len(final_edges) == 0:
        return torch.empty((2, 0), dtype=torch.long)

    rows = [a for a, b in final_edges]
    cols = [b for a, b in final_edges]
    edge_index = torch.tensor([rows, cols], dtype=torch.long)
    return edge_index

def ANN_query(
    Z: np.ndarray,
    top_k: int = 20,
    metric: str = "cosine",
    algorithm: str = "auto",
    include_self: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return neighbor indices and distances for each node.

    - Z: (N,d) numpy array
    - top_k: desired neighbors per node (excluding self if include_self=False)
    - returns (indices, distances) both shape (N, top_k) (indices padded -1 if not enough)
    """
    Z_np = to_numpy(Z)
    N = Z_np.shape[0]
    nbr_k = min(max(1, top_k + (0 if include_self else 1)), N)
    nbrs = NearestNeighbors(n_neighbors=nbr_k, algorithm=algorithm, metric=metric)
    nbrs.fit(Z_np)
    dists, inds = nbrs.kneighbors(Z_np)
    if include_self:
        return inds[:, :top_k], dists[:, :top_k]
    # remove self from each row and pad if necessary
    inds_f = np.full((N, top_k), -1, dtype=int)
    dists_f = np.full((N, top_k), np.inf, dtype=float)
    for i in range(N):
        row = inds[i]
        row_d = dists[i]
        mask = row != i
        filtered = row[mask][:top_k]
        filtered_d = row_d[mask][:top_k]
        if filtered.shape[0] > 0:
            inds_f[i, : filtered.shape[0]] = filtered
            dists_f[i, : filtered_d.shape[0]] = filtered_d
    return inds_f, dists_f

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)

def compute_p_matrix_from_features(
    data, blocks,
    min_p=0.0, max_p=0.05,
    centroid_scale=1.0,    # 用于 sigmoid 映射（centroid_cosine）
    diag_boost=0.1,        # 在对角上额外增强的概率（最后 clip 到 max_p）
    map_via_sigmoid=True,  # 是否用 sigmoid(map_scale * sim) 映射到概率；否则用 linear min-max
    seed=42,
    eps=1e-4,
    lambda_label=3.0,
):
    """
    用节点特征 x 和分区 blocks 计算 SBM 的概率矩阵 p_matrix (k x k).
    参数:
      x: (N, D) numpy/torch 特征
      blocks: (N,) 分区 id (0..k-1)
      method: 'centroid_cosine' | 'centroid_rbf' | 'empirical_sample'
      min_p, max_p: 最小/最大概率（映射后的裁剪范围）
      centroid_scale: 控制 sigmoid 的斜率（仅 centroid_cosine）
      rbf_gamma: rbf_kernel 的 gamma（若 None sklearn 会用 1/n_features）
      empirical_sample: 对于 empirical_sample，为减少复杂度，每对块最多 sample 该数量对
      diag_boost: 在对角上加的额外概率（最后 clip）
      map_via_sigmoid: 是否用 sigmoid 映射（True：使用 sigmoid(scale*sim)，False：线性归一化）
      seed: 随机种子（用于采样）
    返回:
      P: (k,k) ndarray in [min_p, max_p]
    """
    rng = np.random.default_rng(seed)
    x = to_numpy(data.x)
    y = to_numpy(data.y)
    blocks = np.asarray(blocks)
    k = int(blocks.max()) + 1
    N, D = x.shape

    # 1) 计算每个块的节点索引和质心
    block_indices = [np.where(blocks == i)[0] for i in range(k)]
    # 处理可能为空的 block：用零向量作为占位
    centroids = np.zeros((k, D), dtype=float)
    block_sizes = np.zeros(k, dtype=int)
    for i, idx in enumerate(block_indices):
        if idx.size > 0:
            centroids[i] = x[idx].mean(axis=0)
            block_sizes[i] = idx.size
        else:
            centroids[i] = rng.normal(scale=1e-6, size=(D,))

    P = np.zeros((k, k), dtype=float)

    # 余弦相似度
    C_norm = normalize(centroids, axis=1)
    S = C_norm @ C_norm.T  
    s_min, s_max = float(S.min()), float(S.max())
    if s_max - s_min < eps:
        feat_sim = np.clip(S - s_min, 0.0, 1.0)  # 退化成 0/const
    else:
        feat_sim = (S - s_min) / (s_max - s_min)
    if map_via_sigmoid:
        def _sigmoid(a): return 1.0 / (1.0 + np.exp(-a))
        # 把 feat_sim (0..1) 映射到 (-1..1) 再 scale，再 sigmoid 再归一（保持 0..1）
        centered = (feat_sim - 0.5) * 2.0  # in [-1,1]
        s_sig = _sigmoid(centroid_scale * centered)
        # 再归一化到 0..1
        s_sig_min, s_sig_max = s_sig.min(), s_sig.max()
        if s_sig_max - s_sig_min < eps:
            feat_sim = np.clip(s_sig - s_sig_min, 0.0, 1.0)
        else:
            feat_sim = (s_sig - s_sig_min) / (s_sig_max - s_sig_min)
    
    unique_labels, inverse = np.unique(y, return_inverse=True)
    C = np.zeros((k, unique_labels.size), dtype=float)
    for b in range(k):
        idx = block_indices[b]  
        if idx.size == 0:
            continue
        labs, cnts = np.unique(y[idx], return_counts=True)
        for lab, cnt in zip(labs, cnts):
            C[b, np.where(unique_labels == lab)[0][0]] = cnt / idx.size
    label_sim = C @ C.T  # each entry in [0,1]
    print(label_sim)
    # --- 融合 feat_sim 与 label_sim ---
    # combined_sim in [0,1]：简单加权平均（lambda_label 控制 label 的权重）
    if lambda_label < 0:
        raise ValueError("lambda_label must be >= 0")
    combined_sim = (feat_sim + lambda_label * label_sim) / (1.0 + lambda_label)
    # combined_sim = label_sim 
    # --- 映射到概率区间 [min_p, max_p] 并增强对角（diag_boost） ---
    combined_sim = np.clip(combined_sim, 0.0, 1.0)
    P = min_p + (max_p - min_p) * combined_sim

    if diag_boost != 0.0:
        for i in range(k):
            P[i, i] = np.clip(P[i, i] + diag_boost, min_p, max_p)

    # 对称化 & clip 保证数值边界
    P = (P + P.T) / 2.0
    P = np.clip(P, min_p, max_p)
    
    # P[P < 0.01] = 0.0
    return P


def compute_statistics(blocks, adj_matrix):
    """计算划分统计信息"""
    blocks_np = blocks
    adj_np = adj_matrix
    stats = {
        'n_nodes': len(blocks_np),
        'n_edges': np.sum(adj_np) // 2,
        'block_sizes': Counter(blocks_np),
        'graph_density': np.sum(adj_np) / (len(blocks_np) * (len(blocks_np) - 1)),
        'avg_degree': np.sum(adj_np) / len(blocks_np)
    }
    
    # 计算块内/块间连接
    intra_edges, inter_edges = 0, 0
    for i in range(len(blocks_np)):
        for j in range(i+1, len(blocks_np)):
            if adj_np[i, j] > 0:
                if blocks_np[i] == blocks_np[j]:
                    intra_edges += 1
                else:
                    inter_edges += 1
    
    stats['intra_edges'] = intra_edges
    stats['inter_edges'] = inter_edges
    stats['intra_ratio'] = intra_edges / (intra_edges + inter_edges) if (intra_edges + inter_edges) > 0 else 0
    return stats

def get_partition_data(blocks, adj_matrix, edge_index, stats, method, data):
    """返回包含划分和图结构的完整数据"""
    result = type('PartitionData', (), {})()
    result.blocks = blocks
    result.adj_matrix = torch.tensor(adj_matrix, dtype=torch.float)
    result.edge_index = edge_index
    result.stats = stats
    result.method = method
    
    # 保留原始数据引用
    result.x = data.x
    result.y = data.y
    
    return result

import networkx as nx
def visualize_partition(args, data, local_data,n_blocks, blocks, title=None, method='sbm'):
    stats = compute_statistics(blocks, to_scipy_sparse_matrix(data.edge_index).toarray())
    """可视化划分结果和图结构"""
    font = {'family': 'SimHei', 'weight': 'bold', 'size': 16}
    plt.rc('font', **font)
    if title is None:
        title = f"{method.upper()} Partition Visualization"
    
    blocks_np = blocks
    labels_np = data.y.numpy() if hasattr(data.y, 'numpy') else data.y
    
    fig, axes = plt.subplots(2, 2, figsize=(36, 24))
    
    # 1. 标签分布比例热力图
    ax1 = axes[0, 0]
    # distribution = np.zeros((n_blocks, len(np.unique(labels_np))),dtype=float)
    # for block_id in range(n_blocks):
    #     mask = blocks_np == block_id
    #     block_labels = labels_np[mask]
    #     for label in np.unique(labels_np):
    #         distribution[block_id, label] = np.sum(block_labels == label)/len(block_labels) if len(block_labels) > 0 else 1
    distribution = calculate_label_distribution(n_blocks, blocks_np, labels_np)
    sns.heatmap(distribution, annot=True, fmt='.0f', cmap='YlOrRd',
                xticklabels=[f'Label {l}' for l in np.unique(labels_np)],
                yticklabels=[f'Block {b}' for b in range(n_blocks)],
                ax=ax1)
    ax1.set_title('Label Distribution per Partition')
    

    # 2. 分区大小饼图
    ax2 = axes[0, 1]
    block_sizes = [np.sum(blocks_np == i) for i in range(n_blocks)]
    ax2.pie(block_sizes, labels=[f'Block {i}' for i in range(n_blocks)], 
            autopct='%1.1f%%', startangle=90)
    ax2.set_title('Partition Sizes')
    
    # # 3. 邻接矩阵热力图（按分区排序）
    # ax3 = axes[0, 2]
    # block_order = np.argsort(blocks_np)
    adj_matrix_1 = to_scipy_sparse_matrix(local_data[0].edge_index).toarray()
    # sorted_adj = adj_matrix[block_order, :][:, block_order]
    # sns.heatmap(sorted_adj, cmap='Blues', ax=ax3,
    #             xticklabels=False, yticklabels=False)
    # ax3.set_title('Adjacency Matrix (Sorted by Partition)')
    adj_matrix = to_scipy_sparse_matrix(data.edge_index).toarray()
    # 4. 网络图可视化（采样显示）
    ax4 = axes[1, 0]
    G_1 = nx.from_numpy_array(adj_matrix_1)
    G = nx.from_numpy_array(adj_matrix)
    # 采样避免过于密集
    if len(G_1.nodes) > 100:
        nodes_to_keep = random.sample(list(G_1.nodes), 100)
        G_1 = G_1.subgraph(nodes_to_keep)
    #     sampled_blocks = blocks_np[nodes_to_keep]
    # else:
    #     sampled_blocks = blocks_np
    
    # pos = nx.spring_layout(G, seed=args.seed)
    pos = nx.random_layout(G_1, seed=args.seed)
    # pos = nx.spectral_layout(G)
    node_colors = local_data[0].y[nodes_to_keep].numpy() if hasattr(local_data[0].y, 'numpy') else local_data[0].y[nodes_to_keep]
    # nx.draw_networkx_nodes(G, pos, node_color=node_colors, 
    #                         cmap='tab10', node_size=50, ax=ax4)
    # nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax4)
    nx.draw(G_1, pos, node_color=node_colors, 
            cmap='tab10', node_size=100, alpha=0.3, ax=ax4)
    ax4.set_title('Network Structure\n(Node Color Represents Partition)')
    ax4.axis('off')
    
    # 5. 度分布
    
    ax5 = axes[1, 1]
    degrees = [d for n, d in G.degree()]
    ax5.hist(degrees, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    ax5.set_xlabel('degree')
    ax5.set_ylabel('frequency')
    ax5.set_title('Node Degree Distribution')
    ax5.grid(True, alpha=0.3)
    
    # # 6. 连接统计
    # ax6 = axes[1, 2]
    # categories = ['intra', 'inter']
    # values = [stats['intra_edges'], stats['inter_edges']]
    # bars = ax6.bar(categories, values, color=['lightblue', 'lightcoral'])
    # ax6.set_title('intra- vs inter-block')
    # ax6.set_ylabel('n_edges')
    
    # # 在柱状图上添加数值
    # for bar, value in zip(bars, values):
    #     ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
    #             f'{value}', ha='center', va='bottom')
    
    plt.suptitle(title, fontsize=16, fontweight='bold',)
    plt.tight_layout()
    plt.savefig(f"./{title.replace(' ', '_')}_partition_visualization.png")
    plt.close(fig)
    # 打印统计信息
    print(f"\n{title} 统计信息:")
    print(f"- n_nodes: {stats['n_nodes']}")
    print(f"- n_edges: {stats['n_edges']}")
    print(f"- avg_degree: {stats['avg_degree']:.2f}")
    print(f"- graph_density: {stats['graph_density']:.4f}")
    print(f"- intra_ratio: {stats['intra_ratio']:.4f}")
    print(f"- block_sizes: {dict(stats['block_sizes'])}")

    new_fig = plt.figure(figsize=(20, 10))
    distribution = np.zeros((n_blocks, len(np.unique(labels_np))),dtype=float)
    for block_id in range(n_blocks):
        mask = blocks_np == block_id
        block_labels = labels_np[mask]
        for label in np.unique(labels_np):
            distribution[block_id, label] = np.sum(block_labels == label)/len(block_labels) if len(block_labels) > 0 else 1
    sns.heatmap(distribution, annot=True, fmt='.2f', cmap='YlOrRd',
                xticklabels=[f'Label {l}' for l in np.unique(labels_np)],
                yticklabels=[f'Block {b}' for b in range(n_blocks)])
    plt.title('Label Distribution per Partition (Proportion)')
    plt.savefig(f"./{title.replace(' ', '_')}_partition_label_distribution_proportion.png")
    plt.close(new_fig)
    
    