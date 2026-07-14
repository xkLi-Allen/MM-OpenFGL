"""
FCGL Server implementation.
Paper: "Federated Continual Graph Learning" (SIGKDD 2025)
Reference: https://github.com/zyl24/FCGL_POWER
"""

import copy
import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torch_geometric.data import Data
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.utils.basic_utils import idx_to_mask_tensor
from mm_openfgl.flcore.fcgl.utils import (
    construct_self_loop_graph,
    GEModel
)


class FCGLServer(BaseServer):
    """
    FCGL (Federated Continual Graph Learning) Server implementation.
    
    This server implements:
    - Federated averaging of client models
    - Gradient inversion for data-free knowledge distillation
    - Global model refinement with reconstructed prototypes
    - Knowledge distillation weight management across tasks
    
    Attributes:
        local_models: List of local model copies from each client
        global_model: Global aggregated model
        ge_model: Gradient encoding model
        ge_message: Flag for gradient encoding model initialization
        each_class_buffers: Buffer storing reconstructed samples per class
        kd_weight: Knowledge distillation weights for each task
    """
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        """
        Initialize FCGL server.
        
        Args:
            args: Configuration arguments
            global_data: Global dataset
            data_dir: Directory for data storage
            message_pool: Message pool for client-server communication
            device: Computing device (CPU/GPU)
        """
        super(FCGLServer, self).__init__(args, global_data, data_dir, message_pool, device)
        
        # Global model
        self.global_model = self.task.model

        # Initialize local model copies for each client
        self.local_models = [copy.deepcopy(self.global_model).to(device) for _ in range(args.num_clients)]
        
        # Gradient encoding model
        input_dim = global_data.x.shape[1]
        output_dim = args.num_classes if hasattr(args, 'num_classes') else global_data.y.max().item() + 1
        self.ge_model = GEModel(input_dim=input_dim, output_dim=output_dim).to(device)
        
        self.ge_message = False
        
        # Buffers for reconstructed prototypes
        self.each_class_buffers = {
            class_i: [] for class_i in range(output_dim)
        }
        
        # Knowledge distillation weights
        self.kd_weight = []
        
        # FCGL specific parameters
        self.num_recon_nodes = args.num_recon_nodes if hasattr(args, 'num_recon_nodes') else 1
        self.num_it_recon = args.num_it_recon if hasattr(args, 'num_it_recon') else 300
        self.LBFGS_init_lr = args.LBFGS_init_lr if hasattr(args, 'LBFGS_init_lr') else 1.0
        self.lr_g = args.lr_g if hasattr(args, 'lr_g') else 1e-2
        self.weight_decay = args.weight_decay if hasattr(args, 'weight_decay') else 5e-4
        self.num_epoch_g = args.num_epoch_g if hasattr(args, 'num_epoch_g') else 3
        self.decay = args.decay if hasattr(args, 'decay') else 0.3
        self.disable_kd = args.disable_kd if hasattr(args, 'disable_kd') else False
        self.output_dim = output_dim
        
    def execute(self):
        """
        Execute server-side operations:
        1. Aggregate client models (FedAvg)
        2. Reconstruct prototypes from gradients (first round only)
        3. Update local model copies
        4. Refine global model with knowledge distillation
        """
        # Step 1: Federated Averaging
        self._federated_averaging()
        
        # Step 2: Gradient inversion and prototype reconstruction (first round only)
        if self.message_pool["round"] == 0:
            self._reconstruct_prototypes()
        
        # Step 3: Update local model copies
        self._update_local_models()
        
        # Step 4: Global model refinement with knowledge distillation
        if not self.disable_kd:
            self._knowledge_distillation()
        
        self.global_model.eval()
    
    def _federated_averaging(self):
        """
        Aggregate client models using weighted averaging.
        """
        with torch.no_grad():
            num_tot_samples = sum([
                self.message_pool[f"client_{client_id}"]["num_samples"]
                for client_id in range(self.args.num_clients)
            ])
            
            for it, client_id in enumerate(range(self.args.num_clients)):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for (local_param, global_param) in zip(
                    self.message_pool[f"client_{client_id}"]["weight"],
                    self.global_model.parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param
    
    def _reconstruct_prototypes(self):
        """
        Reconstruct prototypes from client gradients using gradient inversion.
        This enables data-free knowledge distillation.
        """
        # Initialize KD weights for current round/task
        task_id = self.message_pool.get("task_id", 0)
        if len(self.kd_weight) <= task_id:
            self.kd_weight.append(
                torch.zeros(size=(self.args.num_clients, self.output_dim)).to(self.device)
            )
        
        # Reconstruct prototypes from each client's gradients
        for client_id in range(self.args.num_clients):
            proto_grads = self.message_pool[f"client_{client_id}"].get("proto_grad", None)
            
            if proto_grads is None:
                continue
            
            for (grad, num) in proto_grads:
                label = self._gradient2label(grad)
                self.kd_weight[task_id][client_id, label] += num
                
                # Gradient inversion to reconstruct prototype
                dummy_x = torch.randn(
                    self.ge_model.lin1.in_features
                ).unsqueeze(0).to(self.device).requires_grad_(True)
                
                label_pred = torch.Tensor([label]).long().to(self.device).requires_grad_(False)
                optimizer = torch.optim.LBFGS([dummy_x], lr=self.LBFGS_init_lr)
                criterion = nn.CrossEntropyLoss().to(self.device)
                
                recon_model = copy.deepcopy(self.ge_model).to(self.device)
                finite_recon = True
                
                # Optimization loop
                for iters in range(self.num_it_recon):
                    def closure():
                        optimizer.zero_grad()
                        pred = recon_model.forward(dummy_x)
                        dummy_loss = criterion(pred, label_pred)
                        
                        dummy_dy_dx = torch.autograd.grad(
                            dummy_loss, 
                            recon_model.parameters(), 
                            create_graph=True
                        )
                        
                        grad_diff = 0
                        for gx, gy in zip(dummy_dy_dx, grad):
                            grad_diff += ((gx - gy) ** 2).sum()
                        grad_diff.backward()
                        return grad_diff
                    
                    current_loss = optimizer.step(closure).item()
                    
                    if not torch.isfinite(torch.tensor(current_loss)):
                        finite_recon = False
                        print(f"Reconstruction loss became non-finite for class {label}, skipping.")
                        break
                    
                    if iters == self.num_it_recon - 1:
                        print(f"Reconstruction loss: {current_loss:.4f}")
                    
                    # Store reconstructed nodes
                    if iters >= self.num_it_recon - self.num_recon_nodes:
                        dummy_data_temp = dummy_x.detach().clone()
                        self.each_class_buffers[label].append(dummy_data_temp)
                
                if finite_recon:
                    print(f"[Server] Reconstructed {self.num_recon_nodes} nodes with class {label} "
                          f"from client {client_id}'s prototype gradient")
    
    def _update_local_models(self):
        """
        Update server's copy of local models with uploaded parameters.
        """
        for client_id in range(self.args.num_clients):
            with torch.no_grad():
                for (old_local_param, local_param) in zip(
                    self.local_models[client_id].parameters(),
                    self.message_pool[f"client_{client_id}"]["weight"]
                ):
                    old_local_param.data.copy_(local_param)
            self.local_models[client_id].eval()
    
    def _knowledge_distillation(self):
        """
        Refine global model using knowledge distillation from local models.
        Uses reconstructed prototypes as distillation data.
        """
        # Prepare optimizer for global model
        optimizer_g = Adam(
            self.global_model.parameters(),
            lr=self.lr_g,
            weight_decay=self.weight_decay
        )
        self.global_model.train()
        
        # Compute normalized KD weights with temporal decay
        normalized_kd_weight = copy.deepcopy(self.kd_weight)
        task_id = self.message_pool.get("task_id", 0)
        
        for t in range(task_id + 1):
            for prev_t in range(0, t):
                normalized_kd_weight[t] += self.kd_weight[prev_t] * (
                    self.decay ** (t - prev_t)
                )
        
        # Normalize weights
        for t in range(task_id + 1):
            for class_i in range(self.output_dim):
                if normalized_kd_weight[t][:, class_i].sum() != 0:
                    normalized_kd_weight[t][:, class_i] /= normalized_kd_weight[t][:, class_i].sum()
        
        # Construct buffer graph from all reconstructed prototypes
        x_all = []
        each_class_mask = {}
        
        for class_i in range(self.output_dim):
            if len(self.each_class_buffers[class_i]) > 0:
                # Filter out any non-finite reconstructed samples
                valid_samples = [
                    sample for sample in self.each_class_buffers[class_i]
                    if torch.isfinite(sample).all()
                ]
                self.each_class_buffers[class_i] = valid_samples
                if len(valid_samples) == 0:
                    continue
                each_class_mask[class_i] = list(range(
                    len(x_all), 
                    len(x_all) + len(valid_samples)
                ))
                x_all += valid_samples
        
        if len(x_all) == 0:
            return  # No prototypes to distill
        
        buffer_graph = construct_self_loop_graph(x=torch.vstack(x_all)).to(self.device)
        
        # Convert masks to tensors
        for class_i in range(self.output_dim):
            if class_i in each_class_mask:
                each_class_mask[class_i] = idx_to_mask_tensor(
                    each_class_mask[class_i], 
                    len(x_all)
                ).to(self.device).bool()
        
        # Knowledge distillation training
        for epoch_g in range(self.num_epoch_g):
            optimizer_g.zero_grad()
            loss_fgt = 0
            
            global_out = self.global_model.forward(buffer_graph)
            global_logits = global_out[0] if isinstance(global_out, (list, tuple)) else global_out
            
            for client_id in range(self.args.num_clients):
                local_out = self.local_models[client_id].forward(buffer_graph)
                local_logits = local_out[0] if isinstance(local_out, (list, tuple)) else local_out
                
                for class_i in range(self.output_dim):
                    if class_i not in each_class_mask or len(self.each_class_buffers[class_i]) == 0:
                        continue
                    
                    loss_fgt += normalized_kd_weight[task_id][client_id, class_i] * \
                        torch.mean(torch.abs(
                            global_logits[each_class_mask[class_i]] - 
                            local_logits[each_class_mask[class_i]]
                        ))
            
            loss_fgt.backward()
            optimizer_g.step()
        
        self.global_model.eval()
    
    def _gradient2label(self, grad):
        """
        Extract class label from gradient.
        
        Args:
            grad: List of gradient tensors
            
        Returns:
            int: Predicted class label
        """
        pred = torch.argmin(grad[-1]).detach().reshape((1,)).requires_grad_(False)
        return pred.item()
    
    def send_message(self):
        """
        Send global model and gradient encoding model to clients.
        """
        self.message_pool["server"] = {
            "weight": list(self.global_model.parameters())
        }
        
        # Send gradient encoding model (only once)
        if not self.ge_message:
            self.message_pool["server"]["ge"] = list(self.ge_model.parameters())
            self.ge_message = True
    
    def save_global_model(self, save_path):
        """
        Save the global model to the specified path.
        
        Args:
            save_path: Path to save the global model
        """
        torch.save(self.global_model.state_dict(), save_path)
        print(f"[Server] Global model saved to {save_path}")
