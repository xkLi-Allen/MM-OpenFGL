



import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


class Model(nn.Module):
    def __init__(self, multi_encoder,num_modal,hidden_dim):
        super(Model,self).__init__()
        self.num_modal = num_modal
        self.multi_encoder = multi_encoder
        self.modal_embeddings = nn.ParameterList()
        self.modality_projectors = nn.ModuleList()
        for i in range(num_modal):
            self.modal_embeddings.append(nn.Parameter(torch.randn(1, hidden_dim)))
            self.modality_projectors.append(nn.Linear(hidden_dim, hidden_dim))

        self.fusion_conv = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim), # 这里用Linear代替论文的Conv1d，因为是处理节点向量
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
        self.temperature = 1.0


    def forward(self, data):
        _data = copy.deepcopy(data)
        batch_size = _data.x.shape[0]
        x = _data.x.clone().detach() # BxH or Bx2H
        if _data.v_dim == 0:
            v_feature = self.modal_embeddings[0] # 1xH
            v_feature = v_feature.expand(batch_size, -1)  # BxH
            x = torch.stack([v_feature, x], dim=1)   # Bx2xH
            _data.v_dim = v_feature.shape[1]
        elif _data.t_dim == 0:
            t_feature = self.modal_embeddings[1]
            t_feature = t_feature.expand(batch_size, -1)  # BxH
            x = torch.stack([x, t_feature], dim=1)
            _data.t_dim = t_feature.shape[1]
        else:
            x = x.view(_data.x.shape[0], 2, -1)   # Bx2xH
        proj_features = []
        for proj, feat in zip(self.modality_projectors, x.permute(1,0,2)):
            proj_features.append(proj(feat))  # list of BxH 
        proj_features = torch.stack(proj_features, dim=1)  # Bx2xH

        scores = torch.bmm(proj_features, proj_features.transpose(1, 2)) # Bx2x2

        mask = torch.eye(self.num_modal, device=scores.device).bool().unsqueeze(0).expand(batch_size, -1, -1)
        scores = scores.masked_fill(mask, float('-inf'))

        attn_weights = F.softmax(scores / self.temperature, dim=2) # Bx2x2

        h_aggregated_stack = torch.bmm(attn_weights, x)  # Bx2xH
        
        cat_feat = torch.cat([x, h_aggregated_stack], dim=-1)  # Bx2x2H
        alpha = self.fusion_conv(cat_feat)

        h_fused = alpha * x + (1 - alpha) * h_aggregated_stack # Bx2xH

        x = h_fused.view(x.shape[0], -1)  # Bx(2*H)
        _data.x = x.clone()
        logits,embed,v_emb,t_emb = self.multi_encoder(_data)
        return logits,embed,v_emb,t_emb

    def named_parameters(self, prefix='', recurse=True):
        for name, param in super().named_parameters(prefix=prefix, recurse=recurse):
            if not (name.endswith('id_embedding') or name.endswith('result_embed')):
                yield name, param
        

        
