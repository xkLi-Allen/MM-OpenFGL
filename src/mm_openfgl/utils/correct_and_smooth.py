import torch
import torch.nn.functional as F
from torch_geometric.utils import to_scipy_sparse_matrix
import numpy as np

class CorrectAndSmooth(torch.nn.Module):
    """
    Correct and Smooth (C&S) a post-processing method for GNNs,
    as described in the paper "Combining Label Propagation and Simple Models Out-performs Deep GNNs".
    """
    def __init__(self, num_correction_layers: int, correction_alpha: float,
                 num_smoothing_layers: int, smoothing_alpha: float,
                 autoscale: bool = True, scale: float = 1.0):
        super().__init__()
        self.num_correction_layers = num_correction_layers
        self.correction_alpha = correction_alpha
        self.num_smoothing_layers = num_smoothing_layers
        self.smoothing_alpha = smoothing_alpha
        self.autoscale = autoscale
        self.scale = scale

    def correct(self, y_soft, y_true, mask, edge_index, num_nodes):
        """
        Corrects predictions based on training error.
        """
        y_soft = y_soft.cpu()
        y_true = y_true.cpu()
        mask = mask.cpu()
        
        adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).tocsr()
        
        error = torch.zeros_like(y_soft)
        error[mask] = y_true[mask] - y_soft[mask]

        for _ in range(self.num_correction_layers):
            error = torch.from_numpy(adj @ error.numpy()).to(torch.float)
            error = self.correction_alpha * error + (1 - self.correction_alpha) * error

        if self.autoscale:
            # Autoscale procedure from the original paper
            smoothed_error = error[mask]
            sigma = smoothed_error.std(dim=0)
            sigma[sigma < 1e-7] = 1.0 # Avoid division by zero
            scaling = 1.0 / sigma
            y_soft += error * scaling
        else:
            y_soft += error * self.scale
            
        return y_soft

    def smooth(self, y_soft, y_true, mask, edge_index, num_nodes):
        """
        Smooths predictions using label propagation.
        """
        y_soft = y_soft.cpu()
        y_true = y_true.cpu()
        mask = mask.cpu()

        adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes).tocsr()
        
        y_proc = y_soft.clone()
        y_proc[mask] = y_true[mask]

        for _ in range(self.num_smoothing_layers):
            y_proc = torch.from_numpy(adj @ y_proc.numpy()).to(torch.float)
            y_proc = self.smoothing_alpha * y_proc
            y_proc[mask] = y_true[mask] # Reset known labels

        return y_proc

    def forward(self, y_soft, y_true, train_mask, edge_index, num_nodes):
        """
        Applies the full C&S pipeline.
        
        Args:
            y_soft (Tensor): The soft predictions (logits or probabilities) from the base model.
            y_true (Tensor): The ground truth labels (one-hot encoded).
            train_mask (Tensor): A boolean mask indicating the training nodes.
            edge_index (Tensor): The graph connectivity in COO format.
            num_nodes (int): The total number of nodes in the graph.
            
        Returns:
            Tensor: The final smoothed predictions.
        """
        y_soft = y_soft.cpu()
        y_true = y_true.cpu()
        train_mask = train_mask.cpu()

        y_corrected = self.correct(y_soft, y_true, train_mask, edge_index, num_nodes)
        y_smoothed = self.smooth(y_corrected, y_true, train_mask, edge_index, num_nodes)
        
        return y_smoothed
