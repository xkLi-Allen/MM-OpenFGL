

from sklearn import base
import torch
import torch.nn as nn



class FedLap_Model(nn.Module):
    _NODE_DEPENDENT_PARAMS = frozenset({'base_model.id_embedding', 'base_model.result_embed'})

    def __init__(self, base_model,num_eigenvectors):
        super(FedLap_Model, self).__init__()
        self.base_model = base_model
        emb_dim = base_model.classifier.in_features
        self.W = nn.Parameter(torch.randn(num_eigenvectors, emb_dim))
        self.norm = nn.LayerNorm(emb_dim)

    def named_parameters(self, prefix='', recurse=True):
        for name, param in super().named_parameters(prefix=prefix, recurse=recurse):
            if name not in self._NODE_DEPENDENT_PARAMS:
                yield name, param

    def forward(self, data,return_embs=False):
        return self.base_model(data,return_embs=return_embs)
    
    
    