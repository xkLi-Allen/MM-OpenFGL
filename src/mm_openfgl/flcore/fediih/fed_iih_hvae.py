import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class HVAE(nn.Module):
    """
    HVAE used in FedIIH for disentangling structural and semantic latent factors.
    """

    def __init__(self, hidden_dim, nfeat, args):
        super().__init__()
        self.latent_factor_dims = hidden_dim
        self.dropout = args.dropout

        # Global prototype vectors
        self.mu_Alpha = nn.Parameter(torch.randn(hidden_dim))
        self.mu_Beta = nn.Parameter(torch.randn(hidden_dim))

        self.ce_loss = nn.BCEWithLogitsLoss()

    def sampling(self, mu_n, logvar_n, mu_e, logvar_e):
        eps_n = torch.randn_like(mu_n)
        eps_e = torch.randn_like(mu_e)
        z_n = mu_n + eps_n * torch.exp(0.5 * logvar_n)
        z_e = mu_e + eps_e * torch.exp(0.5 * logvar_e)
        return z_n, z_e

    def decode(self, z_n, z_e):
        z = torch.cat([z_n, z_e], dim=1)
        return torch.matmul(z, z.t())

    def loss_function(self, data, mu_n, logvar_n, mu_e, logvar_e, Alpha_mu, Beta_mu, edge_logits,adj):
        N = data.num_nodes
        device = mu_n.device

        # Build adjacency matrix
        # adj = torch.zeros((N, N), device=device)
        # for i, j in data.edge_index.t():
        #     adj[i, j] = adj[j, i] = 1.0

        # Reconstruction loss
        recon_loss = self.ce_loss(edge_logits, adj)

        # KL terms (semantic + structural)
        Beta_logvar = torch.zeros_like(mu_n)
        Alpha_logvar = torch.zeros_like(mu_e)

        kl_sem = torch.mean(self._kld(mu_n, logvar_n, Alpha_mu, Beta_logvar))
        kl_str = torch.mean(self._kld(mu_e, logvar_e, Beta_mu, Alpha_logvar))

        return recon_loss + kl_sem + kl_str

    def _kld(self, mu, logvar, mu_prior, logvar_prior):
        return -0.5 * (
            1.0 + logvar - logvar_prior - (torch.pow(mu - mu_prior, 2) + torch.exp(logvar)) / torch.exp(logvar_prior)
        )
