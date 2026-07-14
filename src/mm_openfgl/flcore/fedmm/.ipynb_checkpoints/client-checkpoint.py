from math import log
import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedmm.fedmm_model import Model

class FedMMClient(BaseClient):
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the FedProtoClient.

        Attributes:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(FedMMClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        # self.local_prototype = {}
        if self.args.task in ["link_pred"]:
            num_cls = 1
        else:
            num_cls = self.task.num_global_classes

        self.task.load_custom_model(Model(self.task.model,num_cls, args.hid_dim))
        self.task.loss_fn = self.get_custom_loss_fn()

    def execute(self):
        with torch.no_grad():
            
            for (name, local_param), global_param in zip(self.task.model.named_parameters(), self.message_pool["server"]["weight"]):
                # keep proto classifier aligned and also refresh backbone to match server aggregation
                local_param.data.copy_(global_param)
        self.task.train()
        # self.update_local_prototype()

    def get_custom_loss_fn(self):
        """
        Returns a custom loss function for the FedProto framework. This loss function combines the standard 
        cross-entropy loss with an additional prototype-based regularization term.

        Returns:
            custom_loss_fn (function): A custom loss function.
        """
        def custom_loss_fn(embedding, logits, label, mask):
            
            if logits.dim() == 2:
                logits = logits.unsqueeze(-1)
                logits_ = 1.0- logits
                logits = torch.cat([logits_,logits],dim=-1)
            target = torch.zeros_like(logits).float()

            for class_i in range(self.task.num_global_classes):
                target[label==class_i, :, 0] = 1.0
                target[label==class_i, class_i, 1] = 1.0
                target[label==class_i, class_i, 0] = 0.0

            cross_loss = self.softmax_weighted_loss(target, logits, label, mask)
            dice_loss = self.dice_loss(target, logits, label, mask)
            proto_loss = self.proto_loss(embedding, logits, label, mask)
            return cross_loss + dice_loss + proto_loss
        return custom_loss_fn    

    def proto_loss(self, embedding, logits, label, mask):
         if self.message_pool["round"] == 0 or self.task.num_samples != label.shape[0]: # first round or eval on global
            return 0
         else:
            proto_loss = 0
            for class_i in range(self.task.num_global_classes):
                selected_idx = mask & (label == class_i)
                if selected_idx.sum() == 0:
                    continue
                input = embedding[selected_idx]
                target = self.message_pool["server"]["global_prototype"][class_i].expand_as(input)
                proto_loss += nn.MSELoss()(input, target)
            return proto_loss


    def softmax_weighted_loss(self, target, logits, label, mask):
        for class_i in range(self.task.num_global_classes):
            
            logits_i = logits[mask][:, class_i, ...].softmax(-1)
            target_i = target[mask][:, class_i, ...]

            if class_i == 0:
                cross_loss = -1.0 *  target_i * torch.log(torch.clamp(logits_i, min=0.005, max=1)).float()
            else:
                cross_loss += -1.0 *  target_i * torch.log(torch.clamp(logits_i, min=0.005, max=1)).float()
        
        return cross_loss.mean()


    def dice_loss(self,target, logits, label, mask):

        for class_i in range(self.task.num_global_classes):
            logits_i = logits[mask][:, class_i, ...]
            target_i = target[mask][:, class_i, ...]
            
            intersection = torch.sum(logits_i * target_i)
            dice_loss_i = 1 - (2. * intersection + 1) / (torch.sum(logits_i) + torch.sum(target_i) + 1)
            if class_i == 0:
                dice_loss = dice_loss_i
            else:
                dice_loss += dice_loss_i
        return dice_loss / self.task.num_global_classes

    

    def send_message(self):
        """
        Sends a message to the server containing the number of samples used for training and the 
        local prototypes for each class. This information is used by the server to update the 
        global prototypes and the global model.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters())
            }
