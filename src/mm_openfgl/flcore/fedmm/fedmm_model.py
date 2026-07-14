

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, multi_encoder, num_cls, hidden_dim, fusion_weight=0.5):
        super(Model,self).__init__()

        self.multi_encoder = multi_encoder
        self.fusion_weight = fusion_weight
        if hidden_dim!= multi_encoder.classifier.in_features:
            hidden_dim = multi_encoder.classifier.in_features
        
        self.proto_classifier = nn.ModuleList()
        for _ in range(num_cls):
            self.proto_classifier.append(nn.Linear(hidden_dim, 2))

    def forward(self, data):
        logits, embed, v_emb, t_emb = self.multi_encoder(data)

        proto_outputs = []
        for proto_emb in self.proto_classifier:
            proto_output = proto_emb(embed)
            proto_outputs.append(proto_output.unsqueeze(1))
        proto_outputs = torch.cat(proto_outputs, dim=1)  # B x num_cls x 2
        if self.training:
            # return proto logits + backbone logits for dual supervision
            return (proto_outputs, logits), embed, v_emb, t_emb
        else:
            # inference: fuse backbone logits with proto head for better calibration
            proto_class_logits = proto_outputs[:, :, 1] - proto_outputs[:, :, 0]
            if logits is not None:
                if logits.shape == proto_class_logits.shape:
                    logits = (1 - self.fusion_weight) * logits + self.fusion_weight * proto_class_logits
                elif logits.dim() == 1 and proto_class_logits.dim() == 2 and proto_class_logits.size(1) == 1:
                    logits = (1 - self.fusion_weight) * logits + self.fusion_weight * proto_class_logits.squeeze(1)
                else:
                    logits = proto_class_logits
            else:
                logits = proto_class_logits
            return logits, embed, v_emb, t_emb
        
