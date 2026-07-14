import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class _GCNEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, dropout):
        super().__init__()
        self.dropout = dropout
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.layers.append(GCNConv(input_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim))

        for _ in range(max(num_layers - 1, 0)):
            self.layers.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

    def forward(self, x, edge_index):
        for layer, norm in zip(self.layers, self.norms):
            x = layer(x, edge_index)
            x = F.relu(x)
            x = norm(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def reset_parameters(self):
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()
        for norm in self.norms:
            norm.reset_parameters()


class GraphMAE2(nn.Module):
    """GraphMAE2-style masked autoencoder adapted to the MM_OpenFGL interface."""

    def __init__(
        self,
        v_feat_dim,
        t_feat_dim,
        num_nodes,
        num_layers,
        dim_x,
        output_dim,
        device,
        mask_rate=0.3,
        recon_loss_weight=1.0,
        dropout=0.5,
    ):
        super().__init__()
        self.v_feat_dim = v_feat_dim
        self.t_feat_dim = t_feat_dim
        self.num_nodes = num_nodes
        self.output_dim = output_dim
        self.mask_rate = mask_rate
        self.recon_loss_weight = recon_loss_weight
        self.dropout = dropout

        self.v_proj = None
        self.v_encoder = None
        self.v_decoder = None
        self.v_mask_token = None

        self.t_proj = None
        self.t_encoder = None
        self.t_decoder = None
        self.t_mask_token = None

        if v_feat_dim > 0:
            self.v_proj = nn.Linear(v_feat_dim, dim_x)
            self.v_encoder = _GCNEncoder(dim_x, dim_x, num_layers, dropout)
            self.v_decoder = nn.Sequential(
                nn.Linear(dim_x, dim_x),
                nn.GELU(),
                nn.Linear(dim_x, v_feat_dim),
            )
            self.v_mask_token = nn.Parameter(torch.zeros(dim_x))

        if t_feat_dim > 0:
            self.t_proj = nn.Linear(t_feat_dim, dim_x)
            self.t_encoder = _GCNEncoder(dim_x, dim_x, num_layers, dropout)
            self.t_decoder = nn.Sequential(
                nn.Linear(dim_x, dim_x),
                nn.GELU(),
                nn.Linear(dim_x, t_feat_dim),
            )
            self.t_mask_token = nn.Parameter(torch.zeros(dim_x))

        self.classifier = nn.Linear(dim_x, output_dim)

        self.reset_parameters()

    def reset_parameters(self):
        if self.v_proj is not None:
            nn.init.xavier_normal_(self.v_proj.weight)
            if self.v_proj.bias is not None:
                nn.init.zeros_(self.v_proj.bias)
            self.v_encoder.reset_parameters()
            for layer in self.v_decoder:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
            nn.init.normal_(self.v_mask_token, std=0.02)

        if self.t_proj is not None:
            nn.init.xavier_normal_(self.t_proj.weight)
            if self.t_proj.bias is not None:
                nn.init.zeros_(self.t_proj.bias)
            self.t_encoder.reset_parameters()
            for layer in self.t_decoder:
                if hasattr(layer, "reset_parameters"):
                    layer.reset_parameters()
            nn.init.normal_(self.t_mask_token, std=0.02)

        nn.init.xavier_normal_(self.classifier.weight)
        if self.classifier.bias is not None:
            nn.init.zeros_(self.classifier.bias)

    def _mask_features(self, x, mask_token):
        if not self.training or self.mask_rate <= 0:
            return x, None
        num_nodes = x.size(0)
        if num_nodes == 0:
            return x, None
        num_masked = max(1, int(num_nodes * self.mask_rate))
        perm = torch.randperm(num_nodes, device=x.device)
        mask = torch.zeros(num_nodes, dtype=torch.bool, device=x.device)
        mask[perm[:num_masked]] = True
        x_masked = x.clone()
        x_masked[mask] = mask_token
        return x_masked, mask

    def _encode_modality(self, x_raw, proj, encoder, decoder, mask_token, edge_index):
        x = proj(x_raw)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x_masked, mask = self._mask_features(x, mask_token)
        rep = encoder(x_masked, edge_index)

        if mask is None or not mask.any():
            recon_loss = torch.tensor(0.0, device=x.device)
        else:
            recon = decoder(rep)
            recon_loss = F.mse_loss(recon[mask], x_raw[mask])
        return rep, recon_loss

    def forward(self, data):
        feat, edge_index = data.x, data.edge_index
        v_dim = getattr(data, "v_dim", self.v_feat_dim)
        t_dim = getattr(data, "t_dim", self.t_feat_dim)

        v_rep = None
        t_rep = None
        losses = []

        if v_dim > 0 and self.v_proj is not None:
            v_raw = feat[:, :v_dim]
            v_rep, v_loss = self._encode_modality(
                v_raw,
                self.v_proj,
                self.v_encoder,
                self.v_decoder,
                self.v_mask_token,
                edge_index,
            )
            losses.append(v_loss)

        if t_dim > 0 and self.t_proj is not None:
            t_raw = feat[:, v_dim : v_dim + t_dim]
            t_rep, t_loss = self._encode_modality(
                t_raw,
                self.t_proj,
                self.t_encoder,
                self.t_decoder,
                self.t_mask_token,
                edge_index,
            )
            losses.append(t_loss)

        if v_rep is not None and t_rep is not None:
            representation = 0.5 * (v_rep + t_rep)
        else:
            representation = v_rep if v_rep is not None else t_rep

        logits = self.classifier(representation)

        recon_loss = sum(losses) if losses else torch.tensor(0.0, device=feat.device)
        recon_loss = recon_loss * self.recon_loss_weight

        return logits, representation, v_rep, t_rep, recon_loss
