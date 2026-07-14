import torch
import torch.nn as nn
import torch.nn.functional as F
import scipy.sparse as sp
import numpy as np

class Propagation:
    @staticmethod
    def aggregate_k_hop_features(adj, x, k):
        agg_feat = x.clone()
        current = x.clone()
        degree = adj.sum(dim=1, keepdim=True)
        adj_norm = adj / (degree + 1e-8)
        for _ in range(k):
            current = torch.matmul(adj_norm, current)
            agg_feat += current
        return agg_feat / (k + 1)

class SimilarityFunctions:
    @staticmethod
    def calculate_cosine_similarity(a, b):
        a_norm = F.normalize(a, p=2, dim=-1)
        b_norm = F.normalize(b, p=2, dim=-1)
        return torch.matmul(a_norm, b_norm.t())

class TaskDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.LeakyReLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.zeros_(self.fc1.bias)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))

class ToyGraphBase:
    def __init__(self, pretrain_model, num_class, emb_size, graph_hop):
        self.num_inverse_sample = 10
        self.num_augment_scale = 3
        self.retrieve_num = num_class + 1
        self.noise_retrieve_num = 1
        self.toy_graph_hop = graph_hop - 1
        self.pretrain_model = pretrain_model

        self.resource_keys = torch.empty(0, emb_size).cuda()
        self.resource_values = torch.empty(0, emb_size).cuda()
        self.resource_labels = torch.empty(0, num_class).cuda()

    def build_toy_graph(self, loader):
        for batch in loader:
            x, edge_index, y = batch['x'], batch['edge_index'], batch['y']
            adj = self.edge_to_adj(x.shape[1], edge_index)
            embeddings = self.pretrain_model.inference(x.squeeze(0), adj)
            self._build_base(embeddings, adj, y.squeeze(0))

    def retrieve(self, search_keys, adj, add_noise):
        sim = SimilarityFunctions.calculate_cosine_similarity(search_keys, self.resource_keys)
        topk_num = 2 * self.retrieve_num if add_noise else self.retrieve_num
        _, topk_idx = torch.topk(sim, topk_num, largest=True)

        rag_emb = self.resource_values[topk_idx]
        rag_label = self.resource_labels[topk_idx]

        if add_noise:
            noise_idx = torch.randint(0, self.resource_values.shape[0], 
                                     (search_keys.shape[0], self.noise_retrieve_num)).cuda()
            rag_emb = torch.cat([rag_emb, self.resource_values[noise_idx]], dim=1)
            rag_label = torch.cat([rag_label, self.resource_labels[noise_idx]], dim=1)
        return rag_emb, rag_label

    def _build_base(self, emb, adj, label):
        aug_embs = [emb]
        aug_adjs = [adj]
        for _ in range(self.num_augment_scale - 1):
            noise = torch.randn_like(emb) * 0.01
            aug_embs.append(emb + noise)
            aug_adjs.append(adj)

        for e, a in zip(aug_embs, aug_adjs):
            if self.num_inverse_sample > 0:
                sample_prob = torch.ones(e.shape[0]) / e.shape[0]
                sample_mask = torch.multinomial(sample_prob, self.num_inverse_sample, replacement=True)
                s_key = e[sample_mask]
                s_label = label[sample_mask] if label.dim() > 1 else label.repeat(self.num_inverse_sample, 1)
            else:
                s_key = e
                s_label = label

            s_key = F.normalize(s_key, p=2, dim=-1)
            s_val = Propagation.aggregate_k_hop_features(a, s_key, self.toy_graph_hop)

            self.resource_keys = torch.cat([self.resource_keys, s_key], dim=0)
            self.resource_values = torch.cat([self.resource_values, s_val], dim=0)
            self.resource_labels = torch.cat([self.resource_labels, s_label], dim=0)

    @staticmethod
    def edge_to_adj(n_nodes, edge_index):
        adj = torch.zeros(n_nodes, n_nodes).cuda()
        adj[edge_index[0], edge_index[1]] = 1.0
        adj = (adj + adj.t()) / 2
        return adj

def normalize_adj(adj):
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat = sp.diags(d_inv_sqrt)
    return torch.FloatTensor(adj.dot(d_mat).transpose().dot(d_mat).todense()).cuda()