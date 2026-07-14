


import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseServer

class FedMvpServer(BaseServer):
    """
    FedMvpServer implements the server-side logic for the FedMVP (Federated Missing
    Visual/Text Preprocessing) algorithm. Pretrains cross-modal decoders (v2t_decoder
    and t2v_decoder) using MSE reconstruction, then performs standard FedAvg aggregation.
    """
    def __init__(self, args, global_data, data_dir, message_pool, device):
        super(FedMvpServer, self).__init__(args, global_data, data_dir, message_pool, device)

        self.v2t_decoder = nn.Linear(self.task.data.v_dim, self.task.data.t_dim).to(self.device)
        self.t2v_decoder = nn.Linear(self.task.data.t_dim, self.task.data.v_dim).to(self.device)
        self.pretrain_epochs = 200
        self.pretrain()


    def pretrain(self):
        print("Pretraining modality decoders...")
        loss_fn = nn.MSELoss()

        self.t2v_decoder.train()
        self.v2t_decoder.train()

        optimizer = self.task.default_optim([
            {'params': self.t2v_decoder.parameters(), 'lr': 5e-3, 'weight_decay': self.args.weight_decay},
            {'params': self.v2t_decoder.parameters(), 'lr': 5e-3, 'weight_decay': self.args.weight_decay},
        ])
        v_dim = self.task.data.v_dim
        # t_dim = self.task.data.t_dim
        v_feat = self.task.data.x[:,:v_dim].to(self.device)
        t_feat = self.task.data.x[:,v_dim:].to(self.device)

        for epoch in range(self.pretrain_epochs):
            optimizer.zero_grad()

            v2t_out = self.v2t_decoder(v_feat)
            t2v_out = self.t2v_decoder(t_feat)

            loss_v2t = loss_fn(v2t_out, t_feat)
            loss_t2v = loss_fn(t2v_out, v_feat)
            loss = loss_v2t + loss_t2v

            loss.backward()
            optimizer.step()

            if (epoch+1) % 10 == 0:
                print(f"Pretrain Epoch [{epoch+1}/{self.pretrain_epochs}], Loss: {loss.item():.4f}")

    def send_message(self):
        self.message_pool["server"] = {
            "weight": list(self.task.model.named_parameters()),
        }

    def execute(self):
        """
        Executes the server-side operations. This method aggregates model updates from the 
        clients by computing a weighted average of the model parameters, based on the number 
        of samples each client used for training.
        """
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                
                for (local_param, global_param) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()):
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        # print(it,global_param.data.shape, local_param.shape)
                        global_param.data += weight * local_param

    def save_global_model(self, save_path):
        """
        Save the global model to the specified path.

        Args:
            save_path (str): Path to save the global model.
        """
        torch.save(self.task.model.state_dict(), save_path)
        print(f"Global model saved to {save_path}")