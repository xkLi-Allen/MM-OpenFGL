import os
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import subgraph
from mm_openfgl.trainers.trainer import FGLTrainer
from mm_openfgl.flcore.gfse.gfse_config import config as gfse_config
from mm_openfgl.model.gfse import GFSEEncoder
from mm_openfgl.data.pretrain_dataset_loader import load_pretrain_datasets, build_pretrain_clients


class GFSEFeatureWrapper(nn.Module):
    """Adapter + base model wrapper to inject PSE features."""

    def __init__(self, base_model, adapter):
        super().__init__()
        self.base_model = base_model
        self.adapter = adapter

    def forward(self, data):
        x = data.x
        pse = getattr(data, "pse", None)
        if pse is None:
            return self.base_model(data)
        fused = torch.cat([x, pse], dim=-1)
        data = data.clone()
        data.x = self.adapter(fused)
        return self.base_model(data)


class GFSETrainer(FGLTrainer):
    """GFSE trainer with structural pretraining and frozen encoder finetuning."""

    def __init__(self, args):
        super().__init__(args)
        self.gfse_cfg = gfse_config
        self._init_gfse_modules()

        dataset_name = args.dataset_name[0] if isinstance(args.dataset_name, (list, tuple)) else args.dataset_name
        self.model_path = os.path.join(args.pretrain_model_path, dataset_name, f"clients_{args.num_clients}")

        if os.path.exists(os.path.join(self.model_path, "gfse.pth")) and not self.args.force_pretrain:
            self._load_pretrained_model(self.model_path)
        else:
            os.makedirs(self.model_path, exist_ok=True)
            self.pretrain()

        self._freeze_encoder()
        self.postprocess()

    def _init_gfse_modules(self):
        self.gfse_encoder = GFSEEncoder(
            rw_steps=self.gfse_cfg["rw_steps"],
            hidden_dim=self.gfse_cfg["encoder_hidden_dim"],
            pse_dim=self.gfse_cfg["pse_dim"],
            num_layers=self.gfse_cfg["encoder_layers"],
            heads=self.gfse_cfg["encoder_heads"],
        ).to(self.device)

        pse_dim = self.gfse_cfg["pse_dim"]
        hid_dim = self.gfse_cfg["encoder_hidden_dim"]
        self.spd_head = nn.Sequential(
            nn.Linear(hid_dim * 2, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, 1),
        ).to(self.device)
        self.motif_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, self.gfse_cfg["motif_dim"]),
        ).to(self.device)
        self.comm_head = nn.Sequential(
            nn.Linear(hid_dim, hid_dim),
            nn.LayerNorm(hid_dim),
            nn.ReLU(),
            nn.Linear(hid_dim, hid_dim),
        ).to(self.device)
        self.gcl_proj = nn.Sequential(
            nn.Linear(hid_dim, self.gfse_cfg["gcl_proj_dim"]),
            nn.ReLU(),
            nn.Linear(self.gfse_cfg["gcl_proj_dim"], self.gfse_cfg["gcl_proj_dim"]),
        ).to(self.device)
        self.log_sigmas = nn.Parameter(torch.zeros(4, device=self.device))

    def _freeze_encoder(self):
        for param in self.gfse_encoder.parameters():
            param.requires_grad = False

    def _load_pretrained_model(self, path):
        checkpoint = torch.load(os.path.join(path, "gfse.pth"), map_location="cpu")
        self.gfse_encoder.load_state_dict(checkpoint["encoder"])
        self.spd_head.load_state_dict(checkpoint["spd_head"])
        self.motif_head.load_state_dict(checkpoint["motif_head"])
        self.comm_head.load_state_dict(checkpoint["comm_head"])
        self.gcl_proj.load_state_dict(checkpoint["gcl_proj"])
        self.log_sigmas.data.copy_(checkpoint["log_sigmas"])

    def _save_pretrained_model(self, path):
        torch.save(
            {
                "encoder": self.gfse_encoder.state_dict(),
                "spd_head": self.spd_head.state_dict(),
                "motif_head": self.motif_head.state_dict(),
                "comm_head": self.comm_head.state_dict(),
                "gcl_proj": self.gcl_proj.state_dict(),
                "log_sigmas": self.log_sigmas.detach().cpu(),
            },
            os.path.join(path, "gfse.pth"),
        )

    def train(self):
        for client_id in range(self.args.num_clients):
            self._wrap_task_model(client_id)
        super().train()

    def _wrap_task_model(self, client_id):
        task = self.clients[client_id].task
        if hasattr(task, "_gfse_wrapped") and task._gfse_wrapped:
            return

        input_dim = task.num_feats
        pse_dim = self.gfse_cfg["pse_dim"]
        adapter = nn.Linear(input_dim + pse_dim, input_dim).to(self.device)
        task.model = GFSEFeatureWrapper(task.model, adapter).to(self.device)
        task.optim = task.default_optim(task.model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)
        task._gfse_wrapped = True

    def postprocess(self):
        for client_id in range(self.args.num_clients):
            task = self.clients[client_id].task
            if hasattr(task, "processed_data") and task.processed_data is not None:
                self._inject_pse(task.processed_data)
            if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict):
                self._inject_pse(task.splitted_data)

    def _inject_pse(self, data_dict):
        if "data" not in data_dict:
            return
        data = data_dict["data"]
        data.pse = self._compute_pse(data)

    def _compute_pse(self, data):
        num_nodes = data.num_nodes
        max_nodes = self.gfse_cfg["max_nodes"]
        device = data.x.device if hasattr(data, "x") and data.x is not None else data.edge_index.device
        self.gfse_encoder.eval()
        with torch.no_grad():
            if num_nodes > max_nodes:
                perm = torch.randperm(num_nodes, device=device)[:max_nodes]
                edge_index, _ = subgraph(perm, data.edge_index, relabel_nodes=True, num_nodes=num_nodes)
                sub_x = data.x[perm] if hasattr(data, "x") and data.x is not None else torch.zeros((perm.numel(), 1), device=device)
                sub_y = data.y[perm] if hasattr(data, "y") and data.y is not None else None
                sub_data = Data(x=sub_x, edge_index=edge_index, y=sub_y)
                pse_sub = self.gfse_encoder(sub_data)
                pse = torch.zeros((num_nodes, pse_sub.size(1)), device=device)
                pse[perm] = pse_sub
                return pse

            return self.gfse_encoder(data)

    def pretrain(self):
        best_metric = float("inf")
        num_rounds = getattr(self.args, "num_pretrain_rounds", self.args.num_rounds)

        for round_id in range(num_rounds):
            sampled_clients = sorted(
                random.sample(
                    list(range(self.args.num_clients)),
                    int(self.args.num_clients * self.args.client_frac),
                )
            )
            print(f"pretrain round # {round_id}\t\tsampled_clients: {sampled_clients}")
            self.message_pool["round_id"] = round_id
            self.message_pool["sampled_clients"] = sampled_clients

            for client_id in sampled_clients:
                self._local_pretrain(client_id)

            metric = self.evaluate_pretrain()
            if metric < best_metric:
                best_metric = metric
                self._save_pretrained_model(self.model_path)

    def _local_pretrain(self, client_id):
        task = self.clients[client_id].task
        data_dict = self._get_gfse_data(task)
        sub_data = self._sample_subgraph_data(data_dict["data"])

        optimizer = torch.optim.Adam(
            [
                {"params": self.gfse_encoder.parameters()},
                {"params": self.spd_head.parameters()},
                {"params": self.motif_head.parameters()},
                {"params": self.comm_head.parameters()},
                {"params": self.gcl_proj.parameters()},
                {"params": self.log_sigmas},
            ],
            lr=self.gfse_cfg["pretrain_lr"],
            weight_decay=self.gfse_cfg["pretrain_weight_decay"],
        )

        self.gfse_encoder.train()
        total_loss = 0.0
        for _ in range(self.args.num_pretrain_epochs):
            optimizer.zero_grad()
            _, hidden = self.gfse_encoder(sub_data, return_hidden=True)
            spd_loss = self._spd_loss(hidden, sub_data.edge_index)
            motif_loss = self._motif_loss(sub_data, hidden)
            comm_loss = self._community_loss(hidden, sub_data.edge_index)
            gcl_loss = self._graph_contrastive_loss(sub_data, hidden)

            losses = torch.stack([spd_loss, motif_loss, comm_loss, gcl_loss])
            weighted = torch.exp(-self.log_sigmas) * losses + self.log_sigmas
            loss = weighted.sum()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        return total_loss / max(self.args.num_pretrain_epochs, 1)

    def evaluate_pretrain(self):
        total = 0.0
        num = 0
        for client_id in range(self.args.num_clients):
            task = self.clients[client_id].task
            data_dict = self._get_gfse_data(task)
            sub_data = self._sample_subgraph_data(data_dict["data"])
            with torch.no_grad():
                _, hidden = self.gfse_encoder(sub_data, return_hidden=True)
                spd_loss = self._spd_loss(hidden, sub_data.edge_index)
                motif_loss = self._motif_loss(sub_data, hidden)
                comm_loss = self._community_loss(hidden, sub_data.edge_index)
                gcl_loss = self._graph_contrastive_loss(sub_data, hidden)
                losses = torch.stack([spd_loss, motif_loss, comm_loss, gcl_loss])
                weighted = torch.exp(-self.log_sigmas) * losses + self.log_sigmas
                total += weighted.sum().item()
                num += 1

        avg = total / max(num, 1)
        print(f"GFSE Pretrain Loss: {avg:.4f}")
        return avg

    def _get_gfse_data(self, task):
        if hasattr(task, "processed_data") and task.processed_data is not None:
            return task.processed_data
        if hasattr(task, "splitted_data") and isinstance(task.splitted_data, dict) and "forward_data" in task.splitted_data:
            data = task.splitted_data["forward_data"]
            return {"data": data}
        raise AttributeError("Task has neither processed_data nor forward_data for GFSE pretrain.")

    def _sample_subgraph_data(self, data):
        max_nodes = self.gfse_cfg["max_nodes"]
        num_nodes = data.num_nodes
        if num_nodes <= max_nodes:
            return data

        device = data.x.device if hasattr(data, "x") and data.x is not None else data.edge_index.device
        perm = torch.randperm(num_nodes, device=device)[:max_nodes]
        edge_index, _ = subgraph(perm, data.edge_index, relabel_nodes=True, num_nodes=num_nodes)
        sub_x = data.x[perm] if hasattr(data, "x") and data.x is not None else torch.zeros((perm.numel(), 1), device=device)
        sub_y = data.y[perm] if hasattr(data, "y") and data.y is not None else None
        sub_data = Data(x=sub_x, edge_index=edge_index, y=sub_y)
        sub_data.v_dim = getattr(data, "v_dim", None)
        sub_data.t_dim = getattr(data, "t_dim", None)
        return sub_data

    def _spd_loss(self, embeddings, edge_index):
        num_nodes = embeddings.size(0)
        device = embeddings.device
        num_pairs = min(self.gfse_cfg["spd_pairs"], edge_index.size(1))
        if num_pairs == 0:
            return torch.tensor(0.0, device=device)

        pos_idx = torch.randperm(edge_index.size(1), device=device)[:num_pairs]
        pos_pairs = edge_index[:, pos_idx].t().long().cpu()

        neg_pairs = []
        attempts = 0
        max_attempts = num_pairs * 10
        edge_set = set(tuple(e) for e in pos_pairs.tolist())
        while len(neg_pairs) < num_pairs and attempts < max_attempts:
            a = random.randrange(num_nodes)
            b = random.randrange(num_nodes)
            if a == b:
                attempts += 1
                continue
            if (a, b) in edge_set or (b, a) in edge_set:
                attempts += 1
                continue
            neg_pairs.append((a, b))
            attempts += 1

        if not neg_pairs:
            return torch.tensor(0.0, device=device)

        pairs = pos_pairs.tolist() + neg_pairs
        distances = self._pairwise_spd(edge_index, num_nodes, pairs)
        distances = torch.tensor(distances, device=device, dtype=embeddings.dtype)
        distances = distances / float(self.gfse_cfg["spd_max_hops"] + 1)

        pair_tensor = torch.tensor(pairs, device=device, dtype=torch.long)
        emb_i = embeddings[pair_tensor[:, 0]]
        emb_j = embeddings[pair_tensor[:, 1]]
        pred = self.spd_head(torch.cat([emb_i, emb_j], dim=-1)).squeeze(-1)
        return F.mse_loss(pred, distances)

    def _pairwise_spd(self, edge_index, num_nodes, pairs):
        max_hops = self.gfse_cfg["spd_max_hops"]
        edge_idx = edge_index.t().long().cpu()
        adj_list = [[] for _ in range(num_nodes)]
        for u, v in edge_idx:
            adj_list[u].append(v.item())
            adj_list[v].append(u.item())

        distances = []
        cache = {}
        for src, dst in pairs:
            if src == dst:
                distances.append(0.0)
                continue
            key = (src, dst)
            if key in cache:
                distances.append(cache[key])
                continue
            dist = self._bfs_distance(adj_list, src, dst, max_hops)
            cache[key] = dist
            distances.append(dist)
        return distances

    def _bfs_distance(self, adj_list, src, dst, max_hops):
        visited = set([src])
        frontier = [src]
        dist = 0
        while frontier and dist < max_hops:
            dist += 1
            next_frontier = []
            for node in frontier:
                for nb in adj_list[node]:
                    if nb == dst:
                        return float(dist)
                    if nb not in visited:
                        visited.add(nb)
                        next_frontier.append(nb)
            frontier = next_frontier
        return float(max_hops + 1)

    def _motif_loss(self, data, embeddings):
        target = self._motif_labels(data)
        if target is None:
            return torch.tensor(0.0, device=self.device)
        pred = self.motif_head(embeddings)
        return F.mse_loss(pred, target)

    def _motif_labels(self, data):
        if data.num_nodes > self.gfse_cfg["motif_max_nodes"]:
            return None

        try:
            import importlib

            gt = importlib.import_module("graph_tool")
            g = gt.Graph(directed=False)
            g.add_vertex(data.num_nodes)
            edge_idx = data.edge_index.t().long().cpu().tolist()
            g.add_edge_list(edge_idx)

            triangles = gt.clustering.local_clustering(g).a
            deg = g.get_total_degrees(g.get_vertices())
            path3 = deg * (deg - 1)
            labels = torch.tensor([deg, triangles, path3], dtype=torch.float32).t()
            return torch.log1p(labels).to(self.device)
        except Exception:
            num_nodes = data.num_nodes
            device = data.x.device if hasattr(data, "x") and data.x is not None else data.edge_index.device
            edge_index = data.edge_index
            adj = torch.zeros((num_nodes, num_nodes), device=device)
            adj[edge_index[0], edge_index[1]] = 1.0
            deg = adj.sum(dim=1)
            tri = torch.diagonal(torch.matmul(adj, torch.matmul(adj, adj))) / 2.0
            cluster = (2.0 * tri) / (deg * (deg - 1.0) + self.gfse_cfg["loss_eps"])
            target = torch.stack([deg, tri, cluster], dim=-1)
            return torch.log1p(target)

    def _community_loss(self, embeddings, edge_index):
        num_nodes = embeddings.size(0)
        device = embeddings.device
        labels = self._community_labels(edge_index, num_nodes)
        if labels is None:
            return torch.tensor(0.0, device=device)

        labels = labels.to(device)
        num_pairs = min(self.gfse_cfg["community_pairs"], num_nodes * (num_nodes - 1) // 2)
        idx_i = torch.randint(0, num_nodes, (num_pairs,), device=device)
        idx_j = torch.randint(0, num_nodes, (num_pairs,), device=device)

        z = F.normalize(self.comm_head(embeddings), dim=-1)
        sim = (z[idx_i] * z[idx_j]).sum(dim=-1)
        same = (labels[idx_i] == labels[idx_j]).float()
        margin = self.gfse_cfg["community_margin"]
        pos_loss = same * (1.0 - sim)
        neg_loss = (1.0 - same) * F.relu(sim - margin)
        return (pos_loss + neg_loss).mean()

    def _community_labels(self, edge_index, num_nodes):
        try:
            from sknetwork.clustering import Louvain
            import scipy.sparse as sp

            edge_idx = edge_index.cpu().numpy()
            adj = sp.coo_matrix(
                (torch.ones(edge_idx.shape[1]).numpy(), (edge_idx[0], edge_idx[1])),
                shape=(num_nodes, num_nodes),
            )
            louvain = Louvain(modularity="newman", resolution=1)
            labels = louvain.fit_predict(adj)
            return torch.tensor(labels, dtype=torch.long)
        except Exception:
            edge_idx = edge_index.t().long().cpu()
            adj_list = [[] for _ in range(num_nodes)]
            for u, v in edge_idx:
                adj_list[u].append(v.item())
                adj_list[v].append(u.item())
            labels = -torch.ones(num_nodes, dtype=torch.long)
            current = 0
            for node in range(num_nodes):
                if labels[node] >= 0:
                    continue
                queue = [node]
                labels[node] = current
                while queue:
                    cur = queue.pop()
                    for nb in adj_list[cur]:
                        if labels[nb] < 0:
                            labels[nb] = current
                            queue.append(nb)
                current += 1
            return labels

    def _graph_contrastive_loss(self, data, embeddings):
        temp = self.gfse_cfg["gcl_temp"]
        if hasattr(data, "x") and data.x is not None:
            base_x = data.x
        else:
            base_x = torch.zeros((data.num_nodes, 1), device=data.edge_index.device)
        x1 = self._feature_dropout(base_x, self.gfse_cfg["gcl_feat_drop"])
        x2 = self._feature_dropout(base_x, self.gfse_cfg["gcl_feat_drop"])
        e1 = self._edge_dropout(data.edge_index, self.gfse_cfg["gcl_edge_drop"])
        e2 = self._edge_dropout(data.edge_index, self.gfse_cfg["gcl_edge_drop"])

        g1 = Data(x=x1, edge_index=e1, y=data.y)
        g2 = Data(x=x2, edge_index=e2, y=data.y)
        _, h1 = self.gfse_encoder(g1, return_hidden=True)
        _, h2 = self.gfse_encoder(g2, return_hidden=True)
        z1 = self.gcl_proj(h1).mean(dim=0, keepdim=True)
        z2 = self.gcl_proj(h2).mean(dim=0, keepdim=True)
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        sim = (z1 * z2).sum(dim=-1) / temp
        loss = -torch.log(torch.exp(sim) / (torch.exp(sim) + 1.0))
        return loss.mean()

    def _feature_dropout(self, x, drop_prob):
        if drop_prob <= 0:
            return x
        mask = torch.rand_like(x) > drop_prob
        return x * mask

    def _edge_dropout(self, edge_index, drop_prob):
        if drop_prob <= 0 or edge_index.size(1) == 0:
            return edge_index
        num_edges = edge_index.size(1)
        keep = torch.rand(num_edges, device=edge_index.device) > drop_prob
        return edge_index[:, keep]
