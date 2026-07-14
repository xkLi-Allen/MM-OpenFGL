"""
Utility functions for FCGL implementation.
"""

import copy
import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import coalesce


def weights_init(m):
    """
    Initialize weights for neural network layers.
    
    Args:
        m: Neural network module
    """
    if hasattr(m, "weight"):
        m.weight.data.uniform_(-0.5, 0.5)
    if hasattr(m, "bias"):
        m.bias.data.uniform_(-0.5, 0.5)


class GEModel(nn.Module):
    """
    Gradient Encoding Model for prototype generation.
    
    This model is used to encode class prototypes into gradients
    that can be communicated efficiently and later inverted to
    reconstruct synthetic prototypes on the server.
    """
    
    def __init__(self, input_dim, output_dim):
        """
        Initialize GEModel.
        
        Args:
            input_dim: Input feature dimension
            output_dim: Number of output classes
        """
        super(GEModel, self).__init__()
        self.lin1 = nn.Linear(input_dim, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, 64)
        self.lin4 = nn.Linear(64, output_dim)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input features
            
        Returns:
            Logits for classification
        """
        z1 = self.lin1(x)
        z1 = F.relu(z1)
        z2 = self.lin2(z1)
        z2 = F.relu(z2)
        z3 = self.lin3(z2)
        z3 = F.relu(z3)
        logits = self.lin4(z3)
        return logits


def edge_masking(edge_index, handled, device):
    """
    Mask edges to only keep connections within handled nodes.
    Adds self-loops for handled nodes.
    
    Args:
        edge_index: Edge index tensor [2, num_edges]
        handled: Boolean mask for handled nodes
        device: Computing device
        
    Returns:
        Masked edge index
    """
    num_nodes = edge_index.max().item() + 1
    # normalize handled to indices
    if handled.dtype == torch.bool:
        handled_indices = torch.where(handled)[0]
    else:
        handled_indices = torch.as_tensor(handled, device=device)
    handled_indices = handled_indices[(handled_indices >= 0) & (handled_indices < num_nodes)]
    handled_indices = handled_indices.unique()

    if handled_indices.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=device)

    node_mask = torch.zeros(num_nodes, dtype=torch.bool, device=device)
    node_mask[handled_indices] = True

    # Keep only edges where both endpoints are handled
    mask = node_mask[edge_index[0]] & node_mask[edge_index[1]]
    edge_index = edge_index[:, mask].to(device)

    # Add self-loops for handled nodes
    self_loop_indices = torch.stack([handled_indices, handled_indices], dim=0)
    edge_index = torch.cat([edge_index, self_loop_indices], dim=1).to(device)
    edge_index = coalesce(edge_index)

    return edge_index


def isolate_graph(x, y):
    """
    Create an isolated graph with no edges (only self-loops).
    
    Args:
        x: Node features
        y: Node labels
        
    Returns:
        PyG Data object with isolated nodes
    """
    edge_index = torch.empty((2, 0), dtype=torch.long)
    return Data(x=x, edge_index=edge_index.to(x.device), y=y)


def construct_self_loop_graph(x, y=None):
    """
    Construct a graph with only self-loops.
    
    Args:
        x: Node features
        y: Node labels (optional)
        
    Returns:
        PyG Data object
    """
    edge_index = torch.empty((2, 0), dtype=torch.long).to(x.device)
    if y is not None:
        return Data(x=x, edge_index=edge_index, y=y.to(x.device))
    else:
        return Data(x=x, edge_index=edge_index)


def update_buffer(buffer, replay, train_mask, task_data, embedding, num_samples_per_class, device):
    """
    Update replay buffer with new samples.
    
    Args:
        buffer: Current buffer dict with 'x' and 'y' keys
        replay: Replay strategy ("CM" for coverage max, "random" for random)
        train_mask: Training mask
        task_data: Task-specific graph data
        embedding: Node embeddings
        num_samples_per_class: Number of samples to store per class
        device: Computing device
        
    Returns:
        Updated buffer
    """
    if num_samples_per_class == 0:
        return buffer
    
    if replay == "CM":
        new_buffer = update_coverage_max(
            buffer, train_mask, task_data, embedding, num_samples_per_class, device
        )
    elif replay == "random":
        new_buffer = update_random(
            buffer, train_mask, task_data, num_samples_per_class, device
        )
    else:
        raise ValueError(f"Unknown replay strategy: {replay}")
    
    return new_buffer


def update_random(buffer, train_mask, task_data, num_samples_per_class, device):
    """
    Update buffer with random sampling.
    
    Args:
        buffer: Current buffer
        train_mask: Training mask
        task_data: Task-specific graph data
        num_samples_per_class: Number of samples per class
        device: Computing device
        
    Returns:
        Updated buffer
    """
    train_mask = train_mask.to(device)
    all_classes = torch.unique(task_data.y[train_mask])
    x = []
    y = []
    
    for class_i in all_classes:
        class_i_train_mask = train_mask & (task_data.y == class_i)
        class_i_train_list = class_i_train_mask.nonzero().squeeze().tolist()
        
        if type(class_i_train_list) is not list:
            class_i_train_list = [class_i_train_list]
        
        # Random sampling
        if len(class_i_train_list) >= num_samples_per_class:
            selected_nodes = random.sample(class_i_train_list, num_samples_per_class)
        else:
            selected_nodes = class_i_train_list
        
        if len(selected_nodes) == 0:
            continue
        x.append(task_data.x[selected_nodes])
        y.append(task_data.y[selected_nodes])
    
    if len(x) == 0:
        return buffer
    added_x = torch.cat(x)
    added_y = torch.cat(y)
    
    if buffer["x"] is None:
        new_buffer = {"x": added_x, "y": added_y}
    else:
        new_buffer = {
            "x": torch.cat((buffer["x"], added_x)),
            "y": torch.cat((buffer["y"], added_y))
        }
    
    return new_buffer


def update_coverage_max(buffer, train_mask, task_data, embedding, num_samples_per_class, device, distance=0.1):
    """
    Update buffer with coverage-max sampling strategy.
    Selects diverse samples that maximize coverage of the embedding space.
    
    Args:
        buffer: Current buffer
        train_mask: Training mask
        task_data: Task-specific graph data
        embedding: Node embeddings
        num_samples_per_class: Number of samples per class
        device: Computing device
        distance: Distance threshold for coverage
        
    Returns:
        Updated buffer
    """
    replay = {}
    train_mask = train_mask.to(device)
    all_classes = torch.unique(task_data.y[train_mask])
    x = []
    y = []
    
    for class_i in all_classes:
        class_i_train_mask = train_mask & (task_data.y == class_i)
        class_i_train_list = class_i_train_mask.nonzero().squeeze().tolist()
        
        if type(class_i_train_list) is not list:
            class_i_train_list = [class_i_train_list]
        
        if len(class_i_train_list) == 0:
            continue
        # Compute pairwise distances
        count = 0
        memory = []
        temp_memory = []
        cover = []
        
        dist_matrix = torch.cdist(
            embedding[class_i_train_mask],
            embedding[class_i_train_mask],
            p=2
        )
        if dist_matrix.numel() == 0:
            continue
        distances_mean = torch.mean(dist_matrix)
        dist_bin_matrix = torch.where(
            dist_matrix < distances_mean.item() * distance,
            1,
            0
        )
        
        temp_dist_bin_matrix = copy.deepcopy(dist_bin_matrix)
        
        # Greedy coverage maximization
        while count < num_samples_per_class and count < len(class_i_train_list):
            # Select node that covers most uncovered nodes
            ind = (torch.sum(temp_dist_bin_matrix, 0)).argmax()
            memory.append(class_i_train_list[ind])
            temp_memory.append(ind.item())
            
            target_dist_matrix = temp_dist_bin_matrix[ind, :]
            new_cover = torch.where(target_dist_matrix == 1)[0].tolist()
            cover = list(set(cover) | set(new_cover))
            
            # Mark covered nodes
            temp_dist_bin_matrix[new_cover, :] = 0
            temp_dist_bin_matrix[:, new_cover] = 0
            
            # Reset if most nodes are covered
            if len(cover) >= len(class_i_train_list) * 0.9:
                cover = temp_memory
                temp_dist_bin_matrix = copy.deepcopy(dist_bin_matrix)
                temp_dist_bin_matrix[cover, :] = 0
                temp_dist_bin_matrix[:, cover] = 0
            
            count += 1
        
        replay[class_i.item()] = memory
        
        # Add selected nodes to buffer
        replay_buffer = replay[class_i.item()][:num_samples_per_class]
        if len(replay_buffer) == 0:
            continue
        x.append(task_data.x[replay_buffer])
        y.append(task_data.y[replay_buffer])
    
    added_x = torch.cat(x)
    added_y = torch.cat(y)
    
    if buffer["x"] is None:
        new_buffer = {"x": added_x, "y": added_y}
    else:
        new_buffer = {
            "x": torch.cat((buffer["x"], added_x)),
            "y": torch.cat((buffer["y"], added_y))
        }
    
    return new_buffer
