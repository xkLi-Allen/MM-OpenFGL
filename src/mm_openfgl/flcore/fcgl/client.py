"""
FCGL Client implementation.
Paper: "Federated Continual Graph Learning" (SIGKDD 2025)
Reference: https://github.com/zyl24/FCGL_POWER
"""

import os
import copy
import torch
import torch.nn as nn
from torch.optim import Adam
import torch.nn.functional as F
from torch_geometric.data import Data
from mm_openfgl.flcore.base import BaseClient

from mm_openfgl.flcore.fcgl.utils import (
    update_buffer, 
    isolate_graph, 
    edge_masking,
    GEModel
)


class FCGLClient(BaseClient):
    """
    FCGL (Federated Continual Graph Learning) Client implementation.
    
    This client implements continual learning strategies including:
    - Experience replay with coverage-max or random sampling
    - Gradient encoding for prototype communication
    - Local and global model fusion for embedding generation
    
    Attributes:
        global_model: Copy of the global model
        local_model: Client's local model
        ge_model: Gradient encoding model for prototype generation
        optim: Optimizer for local model
        loss_fn: Loss function (Cross Entropy)
        cache: Cache for task data to avoid recomputation
        local_buffer: Buffer storing replay samples
        proto_grad: Prototype gradients for communication
    """
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initialize FCGL client.
        
        Args:
            args: Configuration arguments
            client_id: Client identifier
            data: Client's local data
            data_dir: Directory for data storage
            message_pool: Message pool for client-server communication
            device: Computing device (CPU/GPU)
        """
        super(FCGLClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        
        # Initialize models
        self.global_model = copy.deepcopy(self.task.model)
        self.local_model = self.task.model
        
        # Gradient encoding model for prototype generation
        input_dim = self.task.data.x.shape[1]
        output_dim = args.num_classes if hasattr(args, 'num_classes') else self.task.data.y.max().item() + 1
        self.ge_model = GEModel(input_dim=input_dim, output_dim=output_dim).to(device)
        
        # Optimizer and loss
        self.optim = Adam(self.local_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.loss_fn = nn.CrossEntropyLoss()
        
        # Cache and buffer for continual learning
        self.cache = {}
        self.local_buffer = {"x": None, "y": None}
        self.proto_grad = None
        
        # FCGL specific parameters
        self.alpha = args.alpha if hasattr(args, 'alpha') else 0.5
        self.beta = args.beta if hasattr(args, 'beta') else 0.01
        self.replay = args.replay if hasattr(args, 'replay') else "CM"
        self.num_samples_per_class = args.num_samples_per_class if hasattr(args, 'num_samples_per_class') else 1
        
    def execute(self):
        """
        Execute local training with continual learning strategies.
        
        Steps:
        1. Sync gradient encoding model from server (first round only)
        2. Generate prototype gradients (first round only)
        3. Download global model parameters
        4. Local training with experience replay
        """
        # Sync gradient encoding model from server (first round only)
        if "ge" in self.message_pool["server"]:
            with torch.no_grad():
                for (local_ge_param, global_ge_param) in zip(
                    self.ge_model.parameters(), 
                    self.message_pool["server"]["ge"]
                ):
                    local_ge_param.data.copy_(global_ge_param)
            print(f"[Client {self.client_id}] Gradient encoding model initialized")
        
        # Get task data
        task_data = self._get_task_data()
        
        # Generate prototype gradients in first round
        if self.message_pool["round"] == 0:
            self.proto_grad = self._encode_gradient(task_data)
        else:
            self.proto_grad = None
        
        # Download global model parameters
        with torch.no_grad():
            for (local_param, global_param) in zip(
                self.local_model.parameters(), 
                self.message_pool["server"]["weight"]
            ):
                local_param.data.copy_(global_param)
            
            for (global_param_copy, global_param) in zip(
                self.global_model.parameters(),
                self.message_pool["server"]["weight"]
            ):
                global_param_copy.data.copy_(global_param)
        
        # Local training
        self._local_training(task_data)
        
    def _local_training(self, task_data):
        """
        Perform local training with experience replay.
        
        Args:
            task_data: Task-specific graph data
        """
        self.local_model.train()
        
        for epoch in range(self.args.num_epochs):
            self.optim.zero_grad()
            
            # Forward pass on current task
            logits, embedding, _,_ = self.local_model.forward(task_data)
            train_mask = self.task.splitted_data["train_mask"]
            loss_train = self.loss_fn(logits[train_mask], task_data.y[train_mask])
            
            # Experience replay on buffer
            if self.local_buffer["x"] is not None:
                buffer_data = isolate_graph(x=self.local_buffer["x"], y=self.local_buffer["y"])
                buffer_data = buffer_data.to(self.device)
                buffer_logits, _, _,_ = self.local_model.forward(buffer_data)
                loss_replay = self.loss_fn(buffer_logits, buffer_data.y)
                
                # Combine current task loss and replay loss
                loss_train = loss_train * self.beta + loss_replay * (1 - self.beta)
            
            loss_train.backward()
            self.optim.step()
        
        self.local_model.eval()
    
    def _get_task_data(self):
        """
        Get task-specific graph data with edge masking.
        
        Returns:
            Data: PyG Data object with masked edges
        """
        # Use cached data if available
        round_id = self.message_pool.get("round", self.message_pool.get("round_id", 0))
        cache_key = f"{round_id}"
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Create task data with edge masking
        whole_data = self.task.data
        train_mask = self.task.splitted_data["train_mask"]
        val_mask = self.task.splitted_data["val_mask"]
        test_mask = self.task.splitted_data["test_mask"]
        handled = train_mask | val_mask | test_mask
        
        # Edge masking to only keep edges within handled nodes
        masked_edge_index = edge_masking(
            whole_data.edge_index, 
            handled=handled, 
            device=self.device
        )
        
        task_data = Data(
            x=whole_data.x,
            edge_index=masked_edge_index,
            y=whole_data.y
        ).to(self.device)
        
        # Cache for future use
        self.cache[cache_key] = task_data
        return task_data
    
    def _encode_gradient(self, task_data):
        """
        Encode class prototypes as gradients for communication.
        
        Args:
            task_data: Task-specific graph data
            
        Returns:
            list: List of (gradient, num_samples) tuples for each class
        """
        self.ge_model.train()
        proto_grad = []
        
        train_mask = self.task.splitted_data["train_mask"]
        ground_truth = task_data.y[train_mask]
        current_classes = torch.unique(ground_truth).tolist()
        
        for class_i in current_classes:
            # Compute class prototype (mean of features)
            class_mask = ground_truth == class_i
            class_i_prototype = torch.mean(
                task_data.x[train_mask][class_mask], 
                dim=0
            )
            num_class_i = class_mask.sum()
            
            print(f"[Client {self.client_id} Round {self.message_pool['round']}] "
                  f"Class {class_i}: {num_class_i} nodes")
            
            # Compute gradient of prototype
            outputs = self.ge_model.forward(class_i_prototype)
            loss_cls = nn.CrossEntropyLoss()(
                outputs, 
                torch.tensor(class_i).long().to(self.device)
            )
            dy_dx = torch.autograd.grad(loss_cls, self.ge_model.parameters())
            original_dy_dx = list((_.detach().clone() for _ in dy_dx))
            
            proto_grad.append((original_dy_dx, num_class_i))
        
        return proto_grad
    
    def update_buffer(self):
        """
        Update replay buffer after task completion.
        Uses coverage-max or random sampling strategy.
        """
        task_data = self._get_task_data()
        
        # Generate embeddings for buffer update
        self.local_model.eval()
        self.global_model.eval()
        
        with torch.no_grad():
            _, embedding_local, _,_ = self.local_model.forward(task_data)
            _, embedding_global, _,_ = self.global_model.forward(task_data)
            
            # Combine local and global embeddings
            embedding = self.alpha * embedding_local + (1 - self.alpha) * embedding_global
        
        # Update buffer with new samples
        self.local_buffer = update_buffer(
            buffer=self.local_buffer,
            replay=self.replay,
            train_mask=self.task.splitted_data["train_mask"],
            task_data=task_data,
            embedding=embedding,
            num_samples_per_class=self.num_samples_per_class,
            device=self.device
        )
    
    def send_message(self):
        """
        Send model parameters and prototype gradients to server.
        """
        self.message_pool[f"client_{self.client_id}"] = {
            "num_samples": self.task.num_samples,
            "weight": list(self.local_model.parameters()),
            "proto_grad": self.proto_grad
        }
