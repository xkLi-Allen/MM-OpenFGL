import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseInputLinear(nn.Module):
    """
    Simple linear projection used in FedIIH PCA initialization.
    """

    def __init__(self, inp_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(inp_dim, out_dim))
        self.bias = nn.Parameter(torch.empty(out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.zeros_(self.bias)

    def forward(self, x):
        return x @ self.weight + self.bias


class DisenConv(nn.Module):
    """
    Disentangled Convolution layer performing factor-wise message passing.
    Implements clustering-style routing used in FedIIH.
    """

    def __init__(self, latent_factor_nums, n_iter=6, tau=1.0):
        super().__init__()
        self.k = latent_factor_nums
        self.n_iter = n_iter
        self.tau = tau

    def forward(self, x, edge_index):
        src, dst = edge_index
        N, H = x.shape
        k = self.k
        d = H // k

        # Reshape to (N, k, d) and normalize
        x_kd = x.view(N, k, d)
        x_kd = F.normalize(x_kd, dim=2)
        x = x_kd.view(N, H)

        z = x[src].view(-1, k, d)
        u = x.clone()
        idx = dst.unsqueeze(-1).repeat(1, H)

        for _ in range(self.n_iter):
            # Compute attention weights
            p = (z * u[dst].view(-1, k, d)).sum(dim=2)
            p = F.softmax(p / self.tau, dim=1)

            # Aggregate factor-specific features
            agg = (z * p.unsqueeze(-1)).view(-1, H)
            new_u = torch.zeros_like(u)
            new_u.scatter_add_(0, idx, agg)
            new_u = new_u + x
            new_u = F.normalize(new_u.view(N, k, d), dim=2).view(N, H)
            u = new_u

        return u


class DisentangledGNN(nn.Module):
    """
    FedIIH backbone model.
    Produces:
        - classification logits
        - latent mu/logvar for VAE via encode_for_HVAE()
    """

    def __init__(self, nfeat, nclass, args):
        super().__init__()

        self.latent_factor_nums = 2
        self.latent_factor_dims = args.hid_dim
        self.dropout = args.dropout
        self.routing_iterations = 6

        # PCA output must be 4 * latent_dim for four latent groups
        self.pca_out_dim = 4 * self.latent_factor_dims
        self.pca = SparseInputLinear(nfeat, self.pca_out_dim)

        # FedIIH routing layers
        if args.num_layers <= 2:
            self.num_layers = 1
            self.num_vae_layers = 1
        else:
            self.num_layers = args.num_layers - 2
            self.num_vae_layers = 2

        self.base_layers = nn.ModuleList(
            [DisenConv(self.latent_factor_nums, self.routing_iterations) for _ in range(self.num_layers)]
        )
        self.mean_layers = nn.ModuleList(
            [DisenConv(self.latent_factor_nums, self.routing_iterations) for _ in range(self.num_vae_layers)]
        )
        self.logstd_layers = nn.ModuleList(
            [DisenConv(self.latent_factor_nums, self.routing_iterations) for _ in range(self.num_vae_layers)]
        )

        # Classifier uses first 2 * latent_dim columns (semantic + structural)
        self.cls_in_dim = self.latent_factor_nums * self.latent_factor_dims
        # align name with server personalization logic (expects 'clf.weight')
        self.clf = nn.Linear(self.cls_in_dim, nclass)

    def _dropout(self, x):
        return F.dropout(x, p=self.dropout, training=self.training)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        x = self._dropout(F.leaky_relu(self.pca(x)))

        for conv in self.base_layers:
            x = self._dropout(F.leaky_relu(conv(x, edge_index)))

        x_cls = x[:, :self.cls_in_dim]
        return self.clf(x_cls)

    def encode_for_HVAE(self, data):
        x, edge_index = data.x, data.edge_index

        x = self._dropout(F.leaky_relu(self.pca(x)))
        for conv in self.base_layers:
            x = self._dropout(F.leaky_relu(conv(x, edge_index)))

        mean = x
        for conv in self.mean_layers:
            mean = self._dropout(F.leaky_relu(conv(mean, edge_index)))

        logvar = x
        for conv in self.logstd_layers:
            logvar = self._dropout(F.leaky_relu(conv(logvar, edge_index)))

        # Split into four latent blocks
        z_mu_n, z_logvar_n, z_mu_e, z_logvar_e = torch.chunk(mean, chunks=4, dim=1)
        lz_mu_n, lz_logvar_n, lz_mu_e, lz_logvar_e = torch.chunk(logvar, chunks=4, dim=1)

        return z_mu_n, lz_logvar_n, z_mu_e, lz_logvar_e
