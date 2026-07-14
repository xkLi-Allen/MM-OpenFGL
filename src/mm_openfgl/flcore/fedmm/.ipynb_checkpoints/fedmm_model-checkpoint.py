

import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, multi_encoder,num_cls,hidden_dim):
        super(Model,self).__init__()

        self.multi_encoder = multi_encoder
        if hidden_dim!= multi_encoder.classifier.in_features:
            hidden_dim = multi_encoder.classifier.in_features
            
        self.proto_classifier = nn.ModuleList()
        for i in range(num_cls):
            # print(num_cls)
            self.proto_classifier.append(nn.Linear(hidden_dim, 2))

    def forward(self, data):
        logits, embed, v_emb, t_emb = self.multi_encoder(data)

        proto_outputs = []
        for i, proto_emb in enumerate(self.proto_classifier):
            proto_output = proto_emb(embed)
            proto_outputs.append(proto_output.unsqueeze(1))
        proto_outputs = torch.cat(proto_outputs, dim=1)  # B x num_cls x 2
        if self.training:
            return proto_outputs,embed, v_emb, t_emb
        else:
            logits = proto_outputs[:,:,1]
            # logits = F.softmax(proto_outputs, dim=-1)
            # print(logits.shape)
            return logits, embed, v_emb, t_emb
        
