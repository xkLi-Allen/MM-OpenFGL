import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.model.base import BaseGNN
from fed_ragraph_utils import ToyGraphBase, TaskDecoder, Propagation


class GCN(nn.Module):
    def __init__(self, in_ft, out_ft, bias=True):
        super().__init__()
        self.fc = nn.Linear(in_ft, out_ft, bias=False)
        self.act = nn.PReLU()
        self.bias = nn.Parameter(torch.zeros(out_ft)) if bias else None
        nn.init.xavier_uniform_(self.fc.weight)

    def forward(self, x, adj, sparse=False):
        x = self.fc(x)
        out = torch.matmul(adj, x) if not sparse else torch.spmm(adj, x)
        return self.act(out + self.bias if self.bias is not None else out)


class PrePrompt(BaseGNN):
    def __init__(self, n_in, n_h, num_layers=1, dropout=0.3):
        super().__init__()
        self.gcn = GCN(n_in, n_h)
        self.dropout = nn.Dropout(dropout)

    def inference(self, x, adj):
        x = self.gcn(x, adj)
        return self.dropout(x)


class RAGraph(BaseGNN):
    def __init__(self, pretrain_model, num_class, emb_size, graph_hop=3, finetune=True, noise_finetune=False):
        super().__init__()
        self.pretrain_model = pretrain_model
        self.num_class = num_class
        self.emb_size = emb_size
        self.finetune = finetune
        self.noise_finetune = noise_finetune
        self.graph_hop = graph_hop
        self.retrieve_weight = 0.5
        self.label_weight = 0.5

        self.toy_graph = ToyGraphBase(pretrain_model, num_class, emb_size, graph_hop)
        if self.finetune:
            self.decoder = TaskDecoder(emb_size, emb_size, num_class)

    def build_resource(self, loader):
        self.toy_graph.build_toy_graph(loader)

    def forward(self, x, edge_index, y=None, mode='predict'):
        adj = ToyGraphBase.edge_to_adj(x.shape[1], edge_index)
        pretrain_emb = self.pretrain_model.inference(x.squeeze(0), adj)
        add_noise = (mode == 'train') and self.noise_finetune

        rag_emb, rag_label = self.toy_graph.retrieve(pretrain_emb, adj, add_noise)

        if self.finetune:
            rag_label_avg = torch.mean(rag_label, dim=1)
            rag_emb_sum = torch.sum(rag_emb, dim=1)
            query_emb = Propagation.aggregate_k_hop_features(adj, pretrain_emb, self.graph_hop)

            hidden_emb = query_emb * (1 - self.retrieve_weight) + rag_emb_sum * self.retrieve_weight
            decode_logit = self.decoder(hidden_emb)
            logit = decode_logit * (1 - self.label_weight) + rag_label_avg * self.label_weight
        else:
            logit = torch.mean(rag_label, dim=1)

        if mode == 'loss' and y is not None:
            loss = F.cross_entropy(logit, y.squeeze(0))
            return logit, loss
        return logit