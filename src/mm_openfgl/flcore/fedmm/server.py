


import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseServer
from mm_openfgl.flcore.fedmm.fedmm_model import Model
class FedMMServer(BaseServer):
    """
    FedMMServer implements the server-side logic for the FedMM (Federated Multi-Modal)
    algorithm. Performs FedAvg aggregation, anneals the prototype head, and computes
    global prototypes with momentum and decay for prototype alignment on clients.
    """
    def __init__(self,  args, global_data, data_dir, message_pool, device):
        super(FedMMServer, self).__init__( args, global_data, data_dir, message_pool, device)
        self.global_prototype = {}
        self.proto_num_classes = self.task.num_global_classes
        fusion_weight = getattr(args, "fedmm_fusion_weight", 0.5)
        self.task.load_custom_model(Model(self.task.model, self.proto_num_classes, args.hid_dim, fusion_weight=fusion_weight))
        self.task.loss_fn = self.get_custom_loss_fn()
        self.proto_momentum = getattr(args, "fedmm_proto_momentum", 0.9)
        self.proto_decay = getattr(args, "fedmm_proto_decay", 0.9)

    def execute(self):
        with torch.no_grad():
            num_tot_samples = sum([self.message_pool[f"client_{client_id}"]["num_samples"] for client_id in self.message_pool[f"sampled_clients"]])
            for it, client_id in enumerate(self.message_pool["sampled_clients"]):
                weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                for local_param, (name,global_param) in zip(self.message_pool[f"client_{client_id}"]["weight"], self.task.model.named_parameters()):
                    # simply average all params (proto head + backbone) using sample-weighted FedAvg
                    if it == 0:
                        global_param.data.copy_(weight * local_param)
                    else:
                        global_param.data += weight * local_param
            # anneal prototype contribution by mixing global proto head with backbone logits
            proto_head = dict(self.task.model.named_parameters())
            for pname, p in proto_head.items():
                if pname.startswith("proto_classifier"):
                    p.mul_(self.proto_decay)

        self.update_global_prototype()
                

    def send_message(self):
        """
        Sends a message to the clients containing the updated global prototypes. These prototypes 
        are used by the clients in their local training processes to ensure alignment with the global model.
        """
        self.message_pool["server"] = {
            "global_prototype": self.global_prototype,
            "weight": list(self.task.model.parameters())
        }

    def update_global_prototype(self):

        with torch.no_grad():
            embedding = self.task.evaluate(mute=True)["embedding"]
            for class_i in range(self.proto_num_classes):
                selected_idx = self.task.train_mask & (self.task.data.y.to(self.device) == class_i)
                if selected_idx.sum() == 0:
                    new_proto = torch.zeros(self.args.hid_dim).to(self.device)
                else:
                    input = embedding[selected_idx]
                    new_proto = torch.mean(input, dim=0)

                if class_i in self.global_prototype:
                    self.global_prototype[class_i] = self.proto_momentum * self.global_prototype[class_i] + (1 - self.proto_momentum) * new_proto
                else:
                    self.global_prototype[class_i] = new_proto


    def get_custom_loss_fn(self):
        """
        Returns a custom loss function for the FedProto framework. This loss function combines the standard 
        cross-entropy loss with an additional prototype-based regularization term.

        Returns:
            custom_loss_fn (function): A custom loss function.
        """
        def custom_loss_fn(embedding, logits, label, mask):
            if isinstance(logits, (list, tuple)):
                proto_logits = logits[0]
            else:
                proto_logits = logits

            label_long = label.long()
            proto_cls_loss = self.multi_head_proto_loss(proto_logits, label_long, mask)
            proto_loss = self.proto_loss(embedding, proto_logits, label_long, mask)
            return proto_cls_loss + proto_loss
        return custom_loss_fn    

    def multi_head_proto_loss(self, proto_logits, label, mask):
        if proto_logits.dim() != 3:
            if proto_logits.dim() == 1 or proto_logits.size(-1) == 1:
                return nn.BCEWithLogitsLoss()(proto_logits[mask].view(-1), label[mask].float().view(-1))
            return nn.CrossEntropyLoss()(proto_logits[mask], label[mask])

        temp = getattr(self.args, "fedmm_head_temp", 1.0)
        focal_gamma = getattr(self.args, "fedmm_focal_gamma", 0.0)
        head_sample_rate = getattr(self.args, "fedmm_head_sample_rate", 1.0)
        neg_weight = getattr(self.args, "fedmm_neg_weight", 1.0 / max(self.proto_num_classes - 1, 1))
        use_cb = getattr(self.args, "fedmm_class_balance", True)

        proto = proto_logits[mask]  # N x C x 2
        labels = label[mask]
        if proto.numel() == 0:
            return 0.0

        log_prob = torch.log_softmax(proto / temp, dim=-1)
        n = labels.shape[0]
        arange = torch.arange(n, device=labels.device)

        pos_log_prob = log_prob[arange, labels, 1]
        neg_log_prob = log_prob[:, :, 0]

        neg_mask = torch.ones_like(neg_log_prob, dtype=torch.bool)
        neg_mask[arange, labels] = False

        if head_sample_rate < 1.0:
            rand_mask = torch.rand_like(neg_log_prob) < head_sample_rate
            neg_mask = neg_mask & rand_mask

        if use_cb:
            counts = torch.bincount(labels, minlength=self.proto_num_classes).float()
            pos_weight = (counts.sum() - counts) / (counts + 1e-6)
            pos_w = pos_weight[labels]
        else:
            pos_w = 1.0

        if focal_gamma > 0:
            pos_p = pos_log_prob.exp()
            neg_p = neg_log_prob.exp()
            pos_factor = (1 - pos_p).pow(focal_gamma)
            neg_factor = (1 - neg_p).pow(focal_gamma)
        else:
            pos_factor = 1.0
            neg_factor = 1.0

        pos_loss = -pos_log_prob * pos_w * pos_factor
        if neg_mask.any():
            neg_loss = -neg_log_prob[neg_mask] * neg_factor[neg_mask]
            neg_loss = neg_loss.mean()
        else:
            neg_loss = 0.0

        return pos_loss.mean() + neg_weight * neg_loss

    def proto_loss(self, embedding, logits, label, mask):
         if self.message_pool["round"] == 0 or self.task.num_samples != label.shape[0]: # first round or eval on global
            return 0
         else:
            proto_loss = 0
            for class_i in range(self.proto_num_classes):
                selected_idx = mask & (label == class_i)
                if selected_idx.sum() == 0:
                    continue
                input = embedding[selected_idx]
                target = self.message_pool["server"]["global_prototype"][class_i].expand_as(input)
                proto_loss += nn.MSELoss()(input, target)
            return proto_loss


    def softmax_weighted_loss(self, target, logits, label, mask):
        return 0.0


    def dice_loss(self,target, logits, label, mask):
        return 0.0


    
