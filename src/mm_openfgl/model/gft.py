import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import negative_sampling

class Pretrain_Model(nn.Module):
    def __init__(self, args, vq, feat_recon, topo_recon, topo_sem_recon):
        super(Pretrain_Model, self).__init__()
        self.args = args
        self.vq = vq
        self.feat_recon = feat_recon
        self.topo_recon = topo_recon
        self.topo_sem_recon = topo_sem_recon
        # self.sem_encoder = encoder
        self.sem_projector = nn.Linear(args.hid_dim, args.hid_dim)

    def forward(self, z, ori_g, aug_g):

        quantize, indices, commit_loss, _ = self.vq(z)

        feat_recon_loss = self.feat_recon_loss(quantize, ori_g.x)
        topo_recon_loss = self.topo_recon_loss(quantize, ori_g.edge_index)
        topo_sem_recon_loss = self.topo_sem_recon_loss(quantize, ori_g.edge_index, ori_g.x)
        sem_recon_loss = self.sem_recon_loss( z,quantize, eta=1.0)
        return quantize, indices,feat_recon_loss, topo_recon_loss, topo_sem_recon_loss, sem_recon_loss, commit_loss
    

    def feat_recon_loss(self, z, x):
        return F.mse_loss(self.feat_recon(z), x)
    
    def topo_recon_loss(self, z, edge_index):
        neg_edge_index = negative_sampling(edge_index, z.size(0), num_neg_samples=edge_index.size(1))

        pos_loss = -torch.log(torch.sigmoid((self.topo_recon(z[edge_index[0]]) * self.topo_recon(z[edge_index[1]])).sum(dim=1) + 1e-15)).mean()
        neg_loss = -torch.log(torch.sigmoid(-(self.topo_recon(z[neg_edge_index[0]]) * self.topo_recon(z[neg_edge_index[1]])).sum(dim=1) + 1e-15)).mean()

        return pos_loss + neg_loss
    
    def topo_sem_recon_loss(self, z, edge_index, x):
        z = torch.cat([z[edge_index[0]], z[edge_index[1]]], dim=-1)
        edge_attr = torch.cat([x[edge_index[0]], x[edge_index[1]]], dim=-1)

        loss = F.mse_loss(self.topo_sem_recon(z), edge_attr)
        return loss
    
    def sem_recon_loss(self, z, quantize, eta=1.0):

        h = self.sem_projector(quantize)

        z = F.normalize(z, dim=-1, p=2)
        h = F.normalize(h, dim=-1, p=2)

        loss = (1-(z * h).sum(dim=-1)).mean()
        return loss
    
    def get_codes(self, z):
        quantize, indices, commit_loss, codes = self.vq(z)
        
        return quantize, commit_loss

        