import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient


class GFTClient(BaseClient):
    """
    GFTClient implements the client-side logic for GFT (Graph Foundation Model with 
    Transferable Tree Vocabulary) in federated learning. This client uses the pretrained 
    encoder and VQ module to perform downstream tasks with prototype-based and 
    linear-based prediction.

    The GFT approach combines:
    1. Prototype-based classification using VQ codes
    2. Linear classification using learned representations
    3. A trade-off parameter to balance both approaches

    Reference: https://github.com/Zehong-Wang/GFT

    Attributes:
        pretrain_model (nn.Module): Pretrained model containing VQ and reconstruction decoders.
        use_proto_clf (bool): Whether to use prototype-based classification.
        use_lin_clf (bool): Whether to use linear classification.
    """
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device, pretrain_model=None):
        """
        Initialize the GFTClient with pretrained model components.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
            pretrain_model (nn.Module, optional): Pretrained model with VQ module.
        """
        super(GFTClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        
        # Store pretrained components
        self.pretrain_model = pretrain_model
        if pretrain_model is not None:
            self.pretrain_model.eval()  # Keep pretrain model in eval mode
            
        # GFT-specific parameters
        self.use_proto_clf = not getattr(args, 'no_proto_clf', False)
        self.use_lin_clf = not getattr(args, 'no_lin_clf', False)
        self.lambda_proto = getattr(args, 'lambda_proto', 1.0)
        self.lambda_act = getattr(args, 'lambda_act', 1.0)
        self.use_z_in_predict = getattr(args, 'use_z_in_predict', False)
        self.trade_off = getattr(args, 'trade_off', 0.5)
        
        # Initialize attributes
        self.linear_decoder = None
        self.decoder_optim = None
        self.num_heads = 1
        self.code_dim = args.hid_dim
        
        # Add linear decoder for classification if needed
        if self.use_lin_clf and hasattr(self.task, 'num_classes'):
            num_heads = self.pretrain_model.vq._codebook.num_codebooks if pretrain_model else 1
            code_dim = self.pretrain_model.vq.codebook_dim if pretrain_model else args.hid_dim
            self.num_heads = num_heads
            self.code_dim = code_dim
            
            # Create linear decoder for activation loss
            self.linear_decoder = nn.Linear(code_dim * num_heads, self.task.num_global_classes * num_heads).to(device)
            
            # Add decoder parameters to optimizer
            self.decoder_optim = self.task.default_optim(self.linear_decoder.parameters())

    def get_codes(self, z):
        """
        Get VQ codes from embeddings.

        Args:
            z (torch.Tensor): Node embeddings from encoder.

        Returns:
            tuple: (codes, commit_loss) where codes are quantized representations.
        """
        if self.pretrain_model is None:
            return z, torch.tensor(0.0).to(z.device)

        with torch.no_grad():
            if hasattr(self, 'emb_proj') and self.emb_proj is not None:
                z = self.emb_proj(z)
            quantize, indices, commit_loss, codes = self.pretrain_model.vq(z)
        
        # codes shape: [n, num_heads, code_dim]
        return codes.reshape(-1, self.num_heads, self.code_dim), commit_loss

    def get_class_prototypes(self, codes, y, num_classes):
        """
        Compute class prototypes from codes and labels.

        Args:
            codes (torch.Tensor): VQ codes [n, num_heads, code_dim].
            y (torch.Tensor): Labels [n].
            num_classes (int): Number of classes.

        Returns:
            torch.Tensor: Prototype embeddings [num_classes, num_heads, code_dim].
        """
        # Handle multi-head codes
        if codes.ndim == 2:
            codes = codes.unsqueeze(1)  # [n, 1, d]
        
        # Compute prototypes for each class and head
        proto_emb = []
        for c in range(num_classes):
            mask = (y == c)
            if mask.sum() > 0:
                class_codes = codes[mask]  # [n_c, h, d]
                proto_emb.append(class_codes.mean(dim=0, keepdim=True))  # [1, h, d]
            else:
                # Handle empty classes with zero prototypes
                proto_emb.append(torch.zeros(1, codes.shape[1], codes.shape[2]).to(codes.device))
        
        proto_emb = torch.cat(proto_emb, dim=0)  # [num_classes, h, d]
        return proto_emb

    def get_proto_logits(self, query_emb, proto_emb):
        """
        Compute logits using prototype-based classification.

        Args:
            query_emb (torch.Tensor): Query embeddings [n, h, d] or [n, d].
            proto_emb (torch.Tensor): Prototype embeddings [c, h, d].

        Returns:
            torch.Tensor: Logits [n, num_classes].
        """
        # Ensure correct dimensions
        if query_emb.ndim == 2:
            query_emb = query_emb.unsqueeze(1)  # [n, 1, d]
        if proto_emb.ndim == 2:
            proto_emb = proto_emb.unsqueeze(1)  # [c, 1, d]
        
        # Compute cosine similarity for each head
        num_heads = max(query_emb.shape[1], proto_emb.shape[1])
        total_logits = 0
        
        for h in range(num_heads):
            q = query_emb[:, min(h, query_emb.shape[1]-1), :]  # [n, d]
            p = proto_emb[:, min(h, proto_emb.shape[1]-1), :]  # [c, d]
            
            # Normalize for cosine similarity
            q = torch.nn.functional.normalize(q, p=2, dim=-1)
            p = torch.nn.functional.normalize(p, p=2, dim=-1)
            
            # Compute similarity: [n, c]
            logits = torch.matmul(q, p.t())
            total_logits += logits
        
        total_logits = total_logits / num_heads
        return total_logits

    def get_lin_logits(self, z):
        """
        Compute logits using linear classification.

        Args:
            z (torch.Tensor): Node embeddings [n, d].

        Returns:
            torch.Tensor: Logits [n, num_classes].
        """
        if self.pretrain_model is None:
            return self.linear_decoder(z).mean(1)

        if hasattr(self, 'emb_proj') and self.emb_proj is not None:
            z = self.emb_proj(z)
        quantize, indices, commit_loss, codes = self.pretrain_model.vq(z)
        # codes shape: [n, num_heads, code_dim]
        codes_flat = codes.reshape(z.shape[0], -1)  # [n, num_heads * code_dim]
        
        pred = self.linear_decoder(codes_flat).reshape(-1, self.num_heads, self.task.num_global_classes)
        return pred.mean(1)  # Average over heads

    def compute_proto_loss(self, query_emb, proto_emb, y):
        """
        Compute prototype-based loss.

        Args:
            query_emb (torch.Tensor): Query embeddings.
            proto_emb (torch.Tensor): Prototype embeddings.
            y (torch.Tensor): Ground truth labels.

        Returns:
            torch.Tensor: Prototype loss.
        """
        logits = self.get_proto_logits(query_emb, proto_emb)
        return torch.nn.functional.cross_entropy(logits, y)

    def compute_activation_loss(self, z, y):
        """
        Compute linear classification loss.

        Args:
            z (torch.Tensor): Node embeddings.
            y (torch.Tensor): Ground truth labels.

        Returns:
            torch.Tensor: Activation loss.
        """
        pred = self.get_lin_logits(z)
        return torch.nn.functional.cross_entropy(pred, y)

    def execute(self):
        """
        Execute local training with GFT's prototype and linear classification.
        """
        # Synchronize model parameters from server
        with torch.no_grad():
            for ((_,local_param), (_,global_param)) in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)
        
        # Train the model
        self.task.model.train()
        if self.use_lin_clf:
            self.linear_decoder.train()
        
        data = self.task.processed_data["data"]
        train_mask = self.task.processed_data["train_mask"]
        y = data.y[train_mask]
        
        # Compute prototypes from training data
        proto_emb = None
        if self.use_proto_clf:
            with torch.no_grad():
                self.task.model.eval()
                logits, z_all, _, _ = self.task.model(data)
                z_train = z_all[train_mask]
                
                # Get codes and compute prototypes
                codes_train, _ = self.get_codes(z_train)
                proto_emb = self.get_class_prototypes(codes_train, y, self.task.num_global_classes).detach()
                self.task.model.train()
        
        # Training loop
        for epoch in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            if self.use_lin_clf:
                self.decoder_optim.zero_grad()
            
            # Forward pass
            logits, z, _, _ = self.task.model(data)
            z_train = z[train_mask]
            
            # Compute losses
            proto_loss = torch.tensor(0.0).to(self.device)
            act_loss = torch.tensor(0.0).to(self.device)
            
            if self.use_proto_clf:
                codes_train, commit_loss = self.get_codes(z_train)
                query_emb = z_train if self.use_z_in_predict else codes_train
                proto_loss = self.compute_proto_loss(query_emb, proto_emb, y) * self.lambda_proto
            
            if self.use_lin_clf:
                act_loss = self.compute_activation_loss(z_train, y) * self.lambda_act
            
            loss = proto_loss + act_loss
            
            # Backward pass
            loss.backward()
            self.task.optim.step()
            if self.use_lin_clf:
                self.decoder_optim.step()

    def send_message(self):
        """
        Send model parameters and decoder parameters to the server.
        """
        message = {
            "num_samples": self.task.num_samples,
            "weight": list(self.task.model.named_parameters())
        }
        
        # Also send linear decoder parameters if used
        if self.use_lin_clf and hasattr(self, 'linear_decoder') and self.linear_decoder is not None:
            message["decoder_weight"] = list(self.linear_decoder.named_parameters())
        
        self.message_pool[f"client_{self.client_id}"] = message
