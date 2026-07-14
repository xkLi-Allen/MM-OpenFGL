"""
Multi-dataset loader for graph foundation model pretraining.

Loads multiple datasets and provides unified access for federated pretraining.
Each dataset is loaded as a separate graph with its own embeddings, enabling
cross-domain pretraining which is the core idea behind graph foundation models.
"""
import os
import copy
import torch
import numpy as np
from types import SimpleNamespace
from mm_openfgl.data.global_dataset_loader import load_global_dataset
from mm_openfgl.configs.config import load_yaml_to_namespace


def load_pretrain_datasets(args):
    """Load multiple datasets for GFM pretraining.

    Args:
        args: Namespace with pretrain_datasets (comma-separated string) and
              pretrain_model_path for config lookup.

    Returns:
        list of Data objects, one per dataset, each with .x, .edge_index, .y,
        .v_dim, .t_dim, .num_classes attributes.
    """
    if args.pretrain_datasets is None:
        return None

    dataset_names = [n.strip() for n in args.pretrain_datasets.split(",") if n.strip()]
    if len(dataset_names) <= 1:
        return None

    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "..", "configs", "dataset")

    datasets = []
    for name in dataset_names:
        yaml_path = os.path.join(config_dir, f"{name}.yaml")
        if not os.path.exists(yaml_path):
            print(f"[MultiDataset] Warning: config not found for '{name}', skipping.")
            continue

        cfg = load_yaml_to_namespace(yaml_path)
        try:
            data = load_global_dataset(cfg.graph_path, cfg.v_emb_path, cfg.t_emb_path)
            data.dataset_name = name
            datasets.append(data)
            print(f"[MultiDataset] Loaded {name}: {data.x.shape[0]} nodes, "
                  f"{data.edge_index.shape[1]} edges, {data.num_classes} classes")
        except Exception as e:
            print(f"[MultiDataset] Failed to load '{name}': {e}")

    if len(datasets) < 2:
        print("[MultiDataset] Need at least 2 datasets; falling back to single-dataset mode.")
        return None

    return datasets


def build_pretrain_clients(datasets, device):
    """Build lightweight pretrain client data from multiple datasets.

    Each dataset becomes one 'pretrain client' with processed_data dict
    matching the structure expected by GFM trainers.

    Returns:
        list of dicts, each with keys: data, train_mask, val_mask, num_samples, dataset_name
    """
    pretrain_clients = []
    for data in datasets:
        data = data.to(device)
        num_nodes = data.x.shape[0]

        indices = torch.randperm(num_nodes)
        n_train = int(num_nodes * 0.6)
        n_val = int(num_nodes * 0.2)

        train_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        val_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
        train_mask[indices[:n_train]] = True
        val_mask[indices[n_train:n_train + n_val]] = True

        pretrain_clients.append({
            "data": data,
            "train_mask": train_mask,
            "val_mask": val_mask,
            "num_samples": num_nodes,
            "dataset_name": getattr(data, "dataset_name", "unknown"),
        })

    return pretrain_clients
