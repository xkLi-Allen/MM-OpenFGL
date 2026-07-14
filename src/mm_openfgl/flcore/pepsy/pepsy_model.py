
import copy
import math
import torch
from copy import deepcopy
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.utils import _pair
from functools import reduce
from operator import mul

class SpecificEmbedding(nn.Module):
    def __init__(self,hidden_dim=768,n_leads=2):
        super(SpecificEmbedding, self).__init__()
        self.hidden_dim = hidden_dim
        self.n_leads = n_leads
        self.imputation = nn.Parameter(torch.randn(1, self.n_leads, self.hidden_dim))
    
    def forward(self,x):
        return self.imputation

class Pool(nn.Module):
    def __init__(self, patch_size=16, embed_dim=768, pool_size=10, top_k=3, dropout_value=0.0):
        super(Pool, self).__init__()
        patch_size_pair = _pair((patch_size, patch_size))
        self.top_k = top_k
        self.pool_size = pool_size
        self.prompt = nn.Parameter(torch.zeros(pool_size, embed_dim))
        self.features_proj = nn.Linear(embed_dim*2, embed_dim, bias=False)
        self.features_dropout = nn.Dropout(dropout_value)

        # Prompt initialization (uniform distribution)
        # val = math.sqrt(6. / float(3 * reduce(mul, patch_size_pair, 1) + embed_dim))
        # nn.init.uniform_(self.prompt.data, -val, val)
        # nn.init.uniform_(self.features_proj.weight, -1, 1)

    def l2_normalize(self, x, dim=None, epsilon=1e-12):
        square_sum = torch.sum(x ** 2, dim=dim, keepdim=True)
        x_inv_norm = torch.rsqrt(torch.maximum(square_sum, torch.tensor(epsilon, device=x.device)))
        return x * x_inv_norm

    def forward(self, x_embed, cls_features=None):
        current_pool_size = self.prompt.shape[0]
        
        # if cls_features is None:
        #     x_embed_mean = torch.max(x_embed, dim=1)[0] 
        # else:
        #     x_embed_mean = cls_features
        
        x_embed_mean = x_embed
        
        prompt_norm = self.l2_normalize(self.prompt, dim=1) # Pool_size, C
        x_embed_mean = self.features_proj(self.features_dropout(x_embed_mean))      # B, 768
        x_embed_norm = self.l2_normalize(x_embed_mean, dim=1) # B, C=768   
         
        similarity = torch.matmul(x_embed_norm, prompt_norm.t()) # B, Pool_size
        _, idx = torch.topk(similarity, k=self.top_k, dim=1) # B, top_k
        # if self.batchwise_prompt:
        prompt_id, id_counts = torch.unique(idx, return_counts=True, sorted=True)       

        if prompt_id.shape[0] < current_pool_size:
            prompt_id = torch.cat([prompt_id, torch.full((current_pool_size - prompt_id.shape[0],), torch.min(idx.flatten()), device=prompt_id.device)])    # current_pool_size=27  
            # [ 1,  2,  4,  7,  8,  9, 12, 13, 14, 15, 18, 19, 20, 21, 22, 23, 24,  1, 1,  1,  1,  1,  1,  1,  1,  1,  1]
            id_counts = torch.cat([id_counts, torch.full((current_pool_size - id_counts.shape[0],), 0, device=id_counts.device)])                           # current_pool_size=27  
            # [284,   1, 511,  44,   4,   1, 511,   2, 170, 511,  14, 240,   4,   5, 168,  81,   9,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0]
        _, major_idx = torch.topk(id_counts, k=self.top_k) # top_k most  frequently exists in id_counts      
        # [511, 511, 511, 284, 240], [ 9,  6,  2,  0, 11]
        major_prompt_id = prompt_id[major_idx] # top_k      

        idx = major_prompt_id.expand(x_embed.shape[0], -1) # B, top_k
        self.top_k_idx = idx[0]
        batched_prompt = self.prompt[idx] # B, top_k, C
        
        x_embed_norm = x_embed_norm.unsqueeze(1) # B, 1, C

        
        return batched_prompt

class Model(nn.Module):
    def __init__(self, multi_encoder,modal_dim=768):
        super(Model, self).__init__()
        self.multi_encoder = multi_encoder
        self.embedding = SpecificEmbedding(hidden_dim=modal_dim)
        self.pool = Pool(embed_dim=modal_dim)
        self.projection = nn.Linear(modal_dim, modal_dim)
        self.n_leads = 2
        self.fusion = nn.Linear(modal_dim*6, modal_dim*2)


    def forward(self, data):
        _data = copy.deepcopy(data)
        x = _data.x.clone().detach() # BxH or Bx2H
        if _data.v_dim == 0:
            v_feature = self.projection(x) # BxH
            x = torch.stack([v_feature, x], dim=1)   # Bx2xH
            _data.v_dim = v_feature.shape[1]
        elif _data.t_dim == 0:
            t_feature = self.projection(x)
            x = torch.stack([x, t_feature], dim=1)
            _data.t_dim = t_feature.shape[1]
        else:
            x = x.view(_data.x.shape[0], 2, -1)   # Bx2xH
        specific_emb = self.embedding(x)
        # specific_emb = torch.ones_like(x)
        specific_emb = specific_emb.expand(x.shape)    # Bx2xH
        x = torch.cat([x, specific_emb], dim=-1)    # Bx2x2H
        # x = x + specific_emb  # Bx2xH
        # data.x = x
        # x = self.multi_encoder(data)
        

        global_prompts = []

        for lead in range(x.shape[1]):
            query = x[:, lead:(lead+1), :]   # Bx1X2H
            batched_prompts = self.pool(query.squeeze(1), cls_features=None)
            
            global_prompts.append(
                torch.mean(batched_prompts, dim=1, keepdim=True))  # BxKxH

        
        global_prompts = torch.cat(global_prompts, dim=1)   # BxMxH

        # global_prompts = global_prompts.repeat(1, 1, 2)  # BxMx2H
        x = torch.cat([x, global_prompts], dim=-1)  # Bx2x3H
        # print(x.shape)
        x = x.view(x.shape[0], -1)  # Bx(6*H)
        x = self.fusion(x)  # Bx(2*H)
        _data.x = x.clone()

        # print(x.shape)

        logits,embed,v_emb,t_emb = self.multi_encoder(_data)

        return logits,embed,v_emb,t_emb

