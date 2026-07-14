import torch
from mm_openfgl.flcore.base import BaseServer


class GFTServer(BaseServer):
    """
    GFTServer implements the server-side logic for GFT (Graph Foundation Model with 
    Transferable Tree Vocabulary) in federated learning. This server aggregates model 
    updates from clients and manages the global model and decoder.

    The GFT server handles:
    1. Aggregation of encoder parameters from clients
    2. Aggregation of linear decoder parameters (if used)
    3. Broadcasting updated global parameters to clients

    Reference: https://github.com/Zehong-Wang/GFT

    Attributes:
        use_lin_clf (bool): Whether linear classification is being used.
        linear_decoder (nn.Module): Global linear decoder for classification.
    """
    
    def __init__(self, args, global_data, data_dir, message_pool, device, pretrain_model=None):
        """
        Initialize the GFTServer.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global dataset accessible by the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between server and clients.
            device (torch.device): Device to run the computations on.
            pretrain_model (nn.Module, optional): Pretrained model with VQ module.
        """
        super(GFTServer, self).__init__(args, global_data, data_dir, message_pool, device)
        
        # Store pretrained components
        self.pretrain_model = pretrain_model
        if pretrain_model is not None:
            self.pretrain_model.eval()
            
        # GFT-specific parameters
        self.use_lin_clf = not getattr(args, 'no_lin_clf', False)
        self.linear_decoder = None  # Initialize as None
        
        # Initialize global linear decoder if needed
        if self.use_lin_clf and pretrain_model is not None:
            num_heads = pretrain_model.vq._codebook.num_codebooks
            code_dim = pretrain_model.vq.codebook_dim
            num_classes = self.task.num_classes
            
            self.linear_decoder = torch.nn.Linear(
                code_dim * num_heads, 
                num_classes * num_heads
            ).to(device)
   
    def execute(self):
        """
        Execute server-side aggregation of model parameters and decoder parameters.
        
        This method performs weighted averaging of:
        1. Encoder parameters from all sampled clients
        2. Linear decoder parameters from all sampled clients (if used)
        """
        with torch.no_grad():
            # Calculate total samples for weighted averaging
            num_tot_samples = sum([
                self.message_pool[f"client_{client_id}"]["num_samples"] 
                for client_id in self.message_pool["sampled_clients"]
            ])
            
            # Aggregate encoder parameters
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                # Aggregate main model parameters
                for ((_,local_param), (_,global_param)) in zip(
                    self.message_pool[f"client_{client_id}"]["weight"], 
                    self.task.model.named_parameters()
                ):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param
            
            # Aggregate decoder parameters if linear classification is used
            if self.use_lin_clf and hasattr(self, 'linear_decoder') and self.linear_decoder is not None and "decoder_weight" in self.message_pool[f"client_{self.message_pool['sampled_clients'][0]}"]:
                for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                    weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                    
                    for ((_,local_param), (_,global_param)) in zip(
                        self.message_pool[f"client_{client_id}"]["decoder_weight"], 
                        self.linear_decoder.named_parameters()
                    ):
                        if it == 0:
                            global_param.data.copy_(weight * local_param)
                        else:
                            global_param.data += weight * local_param
        
    def send_message(self):
        """
        Send updated global model parameters and decoder parameters to clients.
        """
        message = {
            "weight": list(self.task.model.named_parameters())
        }
        
        # Also send linear decoder parameters if used
        if self.use_lin_clf and hasattr(self, 'linear_decoder') and self.linear_decoder is not None:
            message["decoder_weight"] = list(self.linear_decoder.named_parameters())
        
        self.message_pool["server"] = message

    def save_global_model(self, save_path):
        """
        Save the global model and decoder to the specified path.

        Args:
            save_path (str): Path to save the global model.
        """
        # Save main encoder model
        torch.save(self.task.model.state_dict(), save_path)
        print(f"Global encoder model saved to {save_path}")
        
        # Save decoder if used
        if self.use_lin_clf and hasattr(self, 'linear_decoder') and self.linear_decoder is not None:
            decoder_path = save_path.replace(".pth", "_decoder.pth")
            torch.save(self.linear_decoder.state_dict(), decoder_path)
            print(f"Global decoder saved to {decoder_path}")
