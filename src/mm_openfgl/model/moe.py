import torch
import torch.nn as nn


class MoE(nn.Module):
    """Mixture of Experts module for cross-domain and cross-modality alignment"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_experts: int,
        num_selected_experts: int = 2
    ):
        super().__init__()
        self.num_experts = num_experts
        self.num_selected_experts = num_selected_experts
        
        # Expert networks
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim)
            ) for _ in range(num_experts)
        ])
        
        # Gating network
        self.gate_linear = nn.Linear(input_dim, num_experts)
        # Initialize weights with smaller scale for stability
        nn.init.normal_(self.gate_linear.weight, mean=0, std=0.01)
        if self.gate_linear.bias is not None:
            nn.init.zeros_(self.gate_linear.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get expert weights with numerical stability
        gate_logits = self.gate_linear(x)
        # Clamp to prevent overflow in softmax
        gate_logits = torch.clamp(gate_logits, min=-10, max=10)
        weights = torch.softmax(gate_logits, dim=-1)
        
        # Check for NaN (for debugging)
        if torch.isnan(weights).any():
            print(f"Warning: NaN detected in weights. gate_logits stats: min={gate_logits.min()}, max={gate_logits.max()}, mean={gate_logits.mean()}")
        
        # Select top-k experts
        top_weights, top_indices = torch.topk(weights, self.num_selected_experts, dim=-1)
        # Avoid division by zero with epsilon
        top_weights = top_weights / (top_weights.sum(dim=-1, keepdim=True) + 1e-10)
        
        # Compute expert outputs
        expert_outputs = []
        for expert in self.experts:
            expert_outputs.append(expert(x))
        expert_outputs = torch.stack(expert_outputs, dim=1)
        
        # Combine expert outputs
        selected_outputs = torch.gather(
            expert_outputs,
            1,
            top_indices.unsqueeze(-1).expand(-1, -1, expert_outputs.size(-1))
        )
        output = torch.sum(selected_outputs * top_weights.unsqueeze(-1), dim=1)
        
        return output