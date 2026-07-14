import os
import sys
import json
import random
import pandas as pd
from pathlib import Path
try:
    import dgl
except (ImportError, FileNotFoundError, OSError):
    dgl = None
import torch
import numpy as np


def preprocess_dataset(cfg):
    sys.stdout = os.fdopen(sys.stdout.fileno(), "w", buffering=1)
    print("Script starting - testing output...")

    if dgl is None:
        raise RuntimeError(
            "DGL is required for g2image preprocessing but is not available. "
            "Install a compatible DGL version: pip install dgl -f https://data.dgl.ai/wheels/repo.html"
        )

    print(f"Loading graph from {cfg.dataset.graph_path}...")
    graph_list, _ = dgl.load_graphs(cfg.dataset.graph_path)
    g = graph_list[0]

    print("Graph loaded successfully")
    print(f"Graph info: {g}")
    print(f"Number of nodes: {g.num_nodes()}")
    print(f"Number of edges: {g.num_edges()}")

    print(f"Loading node text info from {cfg.dataset.text_path}...")
    df = pd.read_csv(cfg.dataset.text_path)

    print(f"CSV loaded successfully, total rows: {len(df)}")

    node_to_text = {}
    node_to_asin = {}

    for i, row in df.iterrows():
        if cfg.dataset.name in {"Toys", "Movies", "Grocery", "RedditS"}:
            node_id = row["id"]
            text = str(row["text"])
        elif cfg.dataset.name in {"books-nc", "cloth", "ele-fashion", "sports"}:
            node_id = i
            text = str(row["text"])
        elif cfg.dataset.name in {"Bili_Cartoon", "Bili_Dance", "Bili_Food", "Bili_Movie", "Bili_Music", "DY", "QB", "KU", "TN"}:
            node_id = row["id"]
            text = str(row["text_en"])
        elif cfg.dataset.name == "Flickr30k":
            node_id = i
            text = str(row["description1"])
        elif cfg.dataset.name == "SemArt":
            node_id = i

            title = str(row.get("TITLE", "")).strip()
            desc = str(row.get("DESCRIPTION", "")).strip()

            parts = []
            if title:
                parts.append(f"Title: {title}")
            if desc:
                parts.append(f"Description: {desc}")
            text = ". ".join(parts)
        else:
            node_id = i
            text = str(row.get("text", f"Node {i}"))

        node_to_text[node_id] = text
        node_to_asin[node_id] = str(row["id"])

    print(f"Created text mapping for {len(node_to_text)} nodes")
    print(f"Created asin mapping for {len(node_to_asin)} nodes")

    processed_dir = Path(cfg.task.save_data_path) / "processed"
    os.makedirs(processed_dir, exist_ok=True)
    asin_path = processed_dir / "node_2_asin.pt"
    torch.save(node_to_asin, asin_path)
    print(f"Saved node_2_asin.pt to {asin_path}")

    all_nodes = list(range(g.num_nodes()))

    random.seed(42)
    random.shuffle(all_nodes)

    split_idx = int(len(all_nodes) * cfg.task.train_ratio)
    train_nodes = all_nodes[:split_idx]
    test_nodes = all_nodes[split_idx:]

    print(f"Train set size: {len(train_nodes)}")
    print(f"Test set size: {len(test_nodes)}")

    train_dir = Path(cfg.task.save_data_path + "/train")
    test_dir = Path(cfg.task.save_data_path + "/test")

    print(f"Creating directories: {train_dir} and {test_dir}")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    def write_nodes_to_jsonl(nodes, output_path):
        print(f"Writing {len(nodes)} nodes to {output_path}...")
        try:
            with open(output_path, "w") as f:
                for node_id in nodes:
                    node_data = {}

                    node_data["center"] = str(node_id)

                    if node_id in node_to_text:
                        node_data["text"] = node_to_text[node_id]
                    else:
                        node_data["text"] = f"Node {node_id}"

                    neighbors = g.predecessors(node_id).tolist()
                    node_data["neighbors"] = [str(n) for n in neighbors]

                    f.write(json.dumps(node_data) + "\n")
            print(f"Finished writing {output_path}")
            return True
        except Exception as e:
            print(f"Error writing {output_path}: {e}")
            return False

    train_file = os.path.join(train_dir, "metadata.jsonl")
    test_file = os.path.join(test_dir, "metadata.jsonl")

    train_success = write_nodes_to_jsonl(train_nodes, train_file)
    test_success = write_nodes_to_jsonl(test_nodes, test_file)

    print(f"Train file write success: {train_success}")
    print(f"Test file write success: {test_success}")

    if os.path.exists(train_file) and os.path.exists(test_file):
        print("Both files created successfully")
    else:
        print(f"Train file exists: {os.path.exists(train_file)}")
        print(f"Test file exists: {os.path.exists(test_file)}")

    print("Script execution completed")
