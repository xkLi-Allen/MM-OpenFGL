import torch
from mm_openfgl.flcore.base import BaseServer

class FMLServer(BaseServer):
    """
    FMLServer implements the server-side logic for the Federated Mutual Learning (FML)
    algorithm. Aggregates meme model updates from clients using weighted averaging with
    shape compatibility checks, then broadcasts the aggregated meme model.
    """
    
    
    def __init__(self, args, global_data, data_dir, message_pool, device):
        """
        Initializes the FMLServer.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            global_data (object): Global dataset accessible by the server.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between server and clients.
            device (torch.device): Device to run the computations on.
        """
        super(FMLServer, self).__init__(args, global_data, data_dir, message_pool, device)

    @staticmethod
    def _detach_state_dict(model):
        return {name: param.detach().clone() for name, param in model.state_dict().items()}

   
    def execute(self):
        """
        Aggregates meme model state dicts from clients using weighted average.
        Performs shape compatibility checks and skips mismatched parameters.
        """
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            aggregated_state = {}
            param_shapes = {}
            for client_id in self.message_pool["sampled_clients"]:
                client_state = self.message_pool[f"client_{client_id}"]["weight"]
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                for name, tensor in client_state.items():
                    shape = tuple(tensor.shape)
                    if name in param_shapes and param_shapes[name] != shape:
                        continue
                    param_shapes.setdefault(name, shape)
                    detached = tensor.detach().to(self.device)
                    if name not in aggregated_state:
                        aggregated_state[name] = detached * weight
                    else:
                        aggregated_state[name] += detached * weight

            model_state = self.task.model.state_dict()
            skipped = []
            for name, tensor in aggregated_state.items():
                if name in model_state and model_state[name].shape == tensor.shape:
                    model_state[name] = tensor.to(model_state[name].device, dtype=model_state[name].dtype)
                else:
                    skipped.append(name)
            self.task.model.load_state_dict(model_state, strict=False)
            if skipped:
                preview = skipped[:5]
                more = f" (+{len(skipped)-len(preview)} more)" if len(skipped) > len(preview) else ""
                print(f"[FMLServer] skipped {len(skipped)} parameters due to mismatch: {preview}{more}")
        
    def send_message(self):
        """
        Sends the aggregated meme model state dict to all clients.
        """
        self.message_pool["server"] = {
            "weight": self._detach_state_dict(self.task.model)
        }