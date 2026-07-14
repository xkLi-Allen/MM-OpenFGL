import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwapGT(nn.Module):
    """Tokenized transformer with token swapping and center alignment."""

    def __init__(
        self,
        input_dim,
        hid_dim,
        output_dim,
        num_layers=2,
        dropout=0.5,
        heads=4,
        token_k=8,
        num_aug=2,
        swap_steps=2,
        swap_prob=0.5,
        topo_steps=4,
        topo_alpha=0.5,
        fuse_alpha=0.5,
        center_loss_weight=0.1,
        use_center_loss=True,
        knn_chunk_size=1024,
        max_token_nodes=20000,
    ):
        super().__init__()
        self.token_k = token_k
        self.num_aug = num_aug
        self.swap_steps = swap_steps
        self.swap_prob = swap_prob
        self.topo_steps = topo_steps
        self.topo_alpha = topo_alpha
        self.fuse_alpha = fuse_alpha
        self.center_loss_weight = center_loss_weight
        self.use_center_loss = use_center_loss
        self.knn_chunk_size = knn_chunk_size
        self.max_token_nodes = max_token_nodes

        if hid_dim % max(heads, 1) != 0:
            heads = 1
        self.heads = heads

        self.in_proj = nn.Linear(input_dim, hid_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hid_dim,
            nhead=heads,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.readout_proj = nn.Linear(hid_dim * 2, hid_dim)
        self.classifier = nn.Linear(hid_dim, output_dim)
        self.vision_head = nn.Linear(hid_dim, hid_dim)
        self.text_head = nn.Linear(hid_dim, hid_dim)
        self.dropout = dropout

    def forward(self, data, mask=None, return_aux=False):
        x = data.x
        tokens_attr, tokens_topo, topo_x = self._get_tokens(data, x)

        seq_attr, z_attr = self._encode_view(x, tokens_attr)
        seq_topo, z_topo = self._encode_view(topo_x, tokens_topo)

        z_fused = self.fuse_alpha * z_attr + (1.0 - self.fuse_alpha) * z_topo
        z_fused = F.dropout(z_fused, p=self.dropout, training=self.training)

        logits = self.classifier(z_fused)
        v_emb = F.dropout(F.relu(self.vision_head(z_fused)), p=self.dropout, training=self.training)
        t_emb = F.dropout(F.relu(self.text_head(z_fused)), p=self.dropout, training=self.training)

        cal_attr = self._center_alignment_loss(seq_attr, mask)
        cal_topo = self._center_alignment_loss(seq_topo, mask)
        cal_raw = cal_attr + cal_topo

        add_loss = torch.tensor(0.0, device=z_fused.device)
        if self.use_center_loss and self.training:
            add_loss = self.center_loss_weight * cal_raw

        if return_aux:
            aux = {
                "z_attr": z_attr,
                "z_topo": z_topo,
                "seq_attr": seq_attr,
                "seq_topo": seq_topo,
                "center_loss_raw": cal_raw,
                "center_loss_attr": cal_attr,
                "center_loss_topo": cal_topo,
            }
            return logits, z_fused, v_emb, t_emb, add_loss, aux

        return logits, z_fused, v_emb, t_emb, add_loss

    def _encode_view(self, features, tokens):
        if features.size(0) == 0:
            empty = torch.zeros((0, 1 + self.num_aug, self.in_proj.out_features), device=features.device)
            return empty, empty.view(0, -1)

        num_nodes = features.size(0)
        num_seq = tokens.size(1)
        seq_len = tokens.size(2) + 1

        token_feats = features[tokens]  # (N, S, K, D)
        target = features.unsqueeze(1).unsqueeze(2).expand(-1, num_seq, 1, -1)
        seq = torch.cat([target, token_feats], dim=2)  # (N, S, 1+K, D)

        seq = seq.view(num_nodes * num_seq, seq_len, features.size(-1))
        seq = self.in_proj(seq)
        seq = self.transformer(seq)

        seq_repr = seq[:, 0, :].view(num_nodes, num_seq, -1)

        z0 = seq_repr[:, 0, :]
        if num_seq > 1:
            z_aug = seq_repr[:, 1:, :].mean(dim=1)
        else:
            z_aug = torch.zeros_like(z0)
        z = self.readout_proj(torch.cat([z0, z_aug], dim=1))
        return seq_repr, z

    def _center_alignment_loss(self, seq_repr, mask):
        if seq_repr.numel() == 0:
            return torch.tensor(0.0, device=seq_repr.device)

        if mask is not None:
            mask = mask.bool()
            if mask.numel() == seq_repr.size(0):
                seq_repr = seq_repr[mask]

        if seq_repr.numel() == 0:
            return torch.tensor(0.0, device=seq_repr.device)

        center = seq_repr.mean(dim=1, keepdim=True)
        seq_norm = F.normalize(seq_repr, dim=-1)
        center_norm = F.normalize(center, dim=-1)
        cos = (seq_norm * center_norm).sum(dim=-1)
        return 1.0 - cos.mean()

    def _get_tokens(self, data, x):
        cache = getattr(data, "_swapgt_cache", None)
        key = (self.token_k, self.topo_steps, self.topo_alpha, self.max_token_nodes, self.knn_chunk_size)
        device = x.device

        if cache is None:
            cache = {}
            data._swapgt_cache = cache

        cache_key = cache.get("key")
        if cache_key == key:
            tokens_attr = cache.get("tokens_attr")
            tokens_topo = cache.get("tokens_topo")
            topo_x = cache.get("topo_x")
            if tokens_attr is not None and tokens_topo is not None and topo_x is not None:
                if tokens_attr.device != device:
                    tokens_attr = tokens_attr.to(device)
                    tokens_topo = tokens_topo.to(device)
                    topo_x = topo_x.to(device)
                return tokens_attr, tokens_topo, topo_x

        topo_x = self._compute_topo_features(data, x)

        tokens_attr = self._build_tokens(x)
        tokens_topo = self._build_tokens(topo_x)

        cache["key"] = key
        cache["tokens_attr"] = tokens_attr.detach().cpu()
        cache["tokens_topo"] = tokens_topo.detach().cpu()
        cache["topo_x"] = topo_x.detach().cpu()

        return tokens_attr, tokens_topo, topo_x

    def _build_tokens(self, features):
        num_nodes = features.size(0)
        if num_nodes <= 1:
            return torch.zeros((num_nodes, 1 + self.num_aug, 0), device=features.device, dtype=torch.long)

        k = min(self.token_k, num_nodes - 1)
        tokens = self._topk_tokens(features, k)
        return self._swap_tokens(tokens)

    def _topk_tokens(self, features, k):
        num_nodes = features.size(0)
        chunk_size = max(1, self.knn_chunk_size)

        x = F.normalize(features, dim=1)
        tokens = []
        for start in range(0, num_nodes, chunk_size):
            end = min(num_nodes, start + chunk_size)
            sim = torch.matmul(x[start:end], x.t())
            row_ids = torch.arange(start, end, device=features.device)
            sim[torch.arange(end - start, device=features.device), row_ids] = -1e9
            topk = torch.topk(sim, k=k, dim=1).indices
            tokens.append(topk)
        return torch.cat(tokens, dim=0)

    def _swap_tokens(self, tokens):
        num_nodes, k = tokens.size()
        device = tokens.device

        sequences = [tokens]
        if self.num_aug <= 0:
            return tokens.unsqueeze(1)

        for _ in range(self.num_aug):
            curr = tokens.clone()
            for _ in range(self.swap_steps):
                if self.swap_prob <= 0:
                    break
                swap_mask = torch.rand((num_nodes, k), device=device) < self.swap_prob
                if not swap_mask.any():
                    continue
                flat = curr.view(-1)
                rand_idx = torch.randint(0, k, (flat.numel(),), device=device)
                new_tokens = tokens[flat, rand_idx].view(num_nodes, k)
                curr = torch.where(swap_mask, new_tokens, curr)
            sequences.append(curr)

        return torch.stack(sequences, dim=1)

    def _compute_topo_features(self, data, x):
        num_nodes = x.size(0)
        if num_nodes == 0:
            return x

        edge_index = data.edge_index
        row, col = edge_index
        loop = torch.arange(num_nodes, device=edge_index.device)
        row = torch.cat([row, loop])
        col = torch.cat([col, loop])

        deg = torch.bincount(row, minlength=num_nodes).float()
        deg_inv_sqrt = torch.pow(deg, -0.5)
        deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
        values = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        adj = torch.sparse_coo_tensor(
            torch.stack([row, col], dim=0),
            values,
            (num_nodes, num_nodes),
        )

        x0 = x
        x_t = x
        for _ in range(max(1, self.topo_steps)):
            x_t = torch.sparse.mm(adj, x_t)
            x_t = (1.0 - self.topo_alpha) * x0 + self.topo_alpha * x_t
        return x_t
