from math import log
import torch
import torch.nn as nn
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedmm.fedmm_model import Model

class FedMMClient(BaseClient):
    """
    FedMMClient implements the client-side logic for the FedMM (Federated Multi-Modal)
    algorithm. Uses a multi-head prototype classifier with fusion weight. Custom loss
    includes multi-head proto loss (with focal/class-balanced variants), prototype
    alignment loss (MSE to global prototypes), backbone CE, and consistency loss
    (KL between backbone and proto head).
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the FedMMClient.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(FedMMClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        # self.local_prototype = {}
        num_cls = self.task.num_global_classes
        self.proto_num_classes = num_cls
        fusion_weight = getattr(args, "fedmm_fusion_weight", 0.5)
        self.task.load_custom_model(Model(self.task.model, num_cls, args.hid_dim, fusion_weight=fusion_weight))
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
        Returns a custom loss function for FedMM combining multi-head prototype classification
        loss, prototype alignment loss, backbone cross-entropy, and consistency regularization.

        Returns:
            function: A custom loss function.
        """
        def custom_loss_fn(embedding, logits, label, mask):
            # logits may come as (proto_logits, backbone_logits)
            if isinstance(logits, (list, tuple)):
                proto_logits, backbone_logits = logits[0], logits[1]
            else:
                proto_logits, backbone_logits = logits, None

            label_long = label.long()

            # multi-head proto loss (balanced + focal + head sampling)
            proto_cls_loss = self.multi_head_proto_loss(proto_logits, label_long, mask)

            # prototype alignment loss
            proto_loss = self.proto_loss(embedding, proto_logits, label_long, mask)

            # backbone classification loss (if available)
            if backbone_logits is not None:
                if backbone_logits.dim() == 1:
                    ce_backbone = nn.BCEWithLogitsLoss()(backbone_logits[mask], label[mask].float())
                else:
                    ce_backbone = nn.CrossEntropyLoss()(backbone_logits[mask], label_long[mask])
            else:
                ce_backbone = 0.0

            # consistency between backbone logits and proto head
            consistency_weight = getattr(self.args, "fedmm_consistency_weight", 0.1)
            if backbone_logits is not None and consistency_weight > 0:
                proto_class_logits = proto_logits[:, :, 1] - proto_logits[:, :, 0]
                if backbone_logits.shape == proto_class_logits.shape:
                    if backbone_logits.dim() == 1:
                        consistency = nn.MSELoss()(torch.sigmoid(backbone_logits), torch.sigmoid(proto_class_logits))
                    else:
                        temp = getattr(self.args, "fedmm_temp", 1.0)
                        p = torch.log_softmax(backbone_logits / temp, dim=-1)
                        q = torch.softmax(proto_class_logits / temp, dim=-1)
                        consistency = nn.KLDivLoss(reduction="batchmean")(p, q)
                else:
                    consistency = 0.0
            else:
                consistency = 0.0

            return proto_cls_loss + proto_loss + ce_backbone * 0.5 + consistency_weight * consistency
        return custom_loss_fn    

    def multi_head_proto_loss(self, proto_logits, label, mask):
        if proto_logits.dim() != 3:
            # fallback to CE/BCE when multi-head not available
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
