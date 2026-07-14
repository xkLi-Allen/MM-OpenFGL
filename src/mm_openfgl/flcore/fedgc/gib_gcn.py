import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_sparse import SparseTensor, matmul as torch_sparse_matmul


def reparameterize_diagonal(input, mode="diag"):
    mu, logvar = torch.chunk(input, 2, dim=-1)
    logvar = torch.clamp(logvar, min=-200.0, max=200.0)
    std = torch.exp(0.5 * logvar)
    std = torch.clamp(std, min=1e-6)
    eps = torch.randn_like(std)
    dist = torch.distributions.Normal(mu, std)
    return dist, mu + eps * std


def sample(dist, num_samples):
    return dist.rsample((num_samples,))


class GibGCN(nn.Module):
    """Lightweight GIB-based GCN with FedGC support."""

    def __init__(self, nfeat, nhid, nclass, nlayers=2, dropout=0.5, lr=0.01,
                 weight_decay=5e-4, with_relu=True, with_bias=True, with_bn=False, device=None, **kwargs):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nfeat = nfeat
        self.nclass = nclass
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.with_relu = with_relu
        self.with_bn = with_bn

        self.z_w = nn.Linear(nfeat, 2 * nhid)
        self.layers = nn.ModuleList()
        if nlayers == 1:
            self.layers.append(GraphConvolution(nfeat, nclass, with_bias=with_bias))
        else:
            self.layers.append(GraphConvolution(nhid, nhid, with_bias=with_bias))
            if with_bn:
                self.bns = nn.ModuleList([nn.BatchNorm1d(nhid)])
            for _ in range(nlayers - 2):
                self.layers.append(GraphConvolution(nhid, nhid, with_bias=with_bias))
                if with_bn:
                    self.bns.append(nn.BatchNorm1d(nhid))
            self.layers.append(GraphConvolution(nhid, nclass, with_bias=with_bias))

        self.init_weights()

    def init_weights(self):
        for layer in self.layers:
            layer.reset_parameters()
        if self.with_bn:
            for bn in self.bns:
                bn.reset_parameters()

    def _build_adj(self, data):
        if hasattr(data, "adj_t") and data.adj_t is not None:
            return data.adj_t
        return SparseTensor.from_edge_index(
            data.edge_index,
            sparse_sizes=(data.num_nodes, data.num_nodes),
        )

    def forward(self, data, return_loss=False):
        adj = self._build_adj(data).to(self.device)
        x = data.x

        features = self.z_w(x)
        z_x_hat = torch_sparse_matmul(adj, features)
        z_x_hat = torch.clamp(z_x_hat, min=-10.0, max=10.0)
        self.dist, z_x = reparameterize_diagonal(z_x_hat, mode="diag")
        z_x = sample(self.dist, 1).mean(0)

        self.q_z_x = torch.distributions.Normal(
            loc=torch.zeros_like(z_x),
            scale=torch.ones_like(z_x),
        )
        z_logit = self.dist.log_prob(z_x).sum(-1).mean()
        prior_logit = self.q_z_x.log_prob(z_x).sum(-1).mean()
        l2 = torch.nan_to_num(z_logit - prior_logit, nan=0.0, posinf=0.0, neginf=0.0)

        x = z_x
        for ix, layer in enumerate(self.layers):
            x = layer(x, adj)
            if ix != len(self.layers) - 1:
                if self.with_bn:
                    x = self.bns[ix](x)
                if self.with_relu:
                    x = F.relu(x)
                x = F.dropout(x, self.dropout, training=self.training)

        output = F.log_softmax(x, dim=1)
        # return output, final embedding, latent z, duplicated embedding (for compatibility), and regularization
        return output, x, z_x, x, l2

    def forward_sampler(self, x, adjs):
        features = self.z_w(x)
        for i, (adj, _, _) in enumerate(adjs):
            adj = adj.to(self.device)
            features = torch_sparse_matmul(adj, features)
            features = torch.clamp(features, min=-10.0, max=10.0)
            if i == 0:
                z_x_hat = features
                self.dist, z_x = reparameterize_diagonal(z_x_hat, mode="diag")
                features = sample(self.dist, 1).mean(0)

        x = features
        for ix, layer in enumerate(self.layers):
            x = layer(x, adjs[-1][0] if ix > 0 else adjs[0][0])
            if ix != len(self.layers) - 1:
                if self.with_bn:
                    x = self.bns[ix](x)
                if self.with_relu:
                    x = F.relu(x)
                x = F.dropout(x, self.dropout, training=self.training)
        return F.log_softmax(x, dim=1)


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, with_bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        self.bias = nn.Parameter(torch.FloatTensor(out_features)) if with_bias else None
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input, adj):
        support = torch.mm(input, self.weight)
        if isinstance(adj, SparseTensor):
            output = torch_sparse_matmul(adj, support)
        else:
            output = torch.spmm(adj, support)
        return output + self.bias if self.bias is not None else output