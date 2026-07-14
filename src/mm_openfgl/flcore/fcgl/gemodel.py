
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.model.gcn import GCN
from mm_openfgl.model.gat import GAT

def load_model(name,input_dim, hid_dim, output_dim, dropout):

    if name == "gcn":
        return GCN(input_dim, hid_dim, output_dim, dropout)
    elif name == "gat":
        return GAT(input_dim, hid_dim, output_dim, dropout=dropout)

class GEModel(nn.Module):
    
    def __init__(self, input_dim, output_dim):
        super(GEModel, self).__init__()
        self.lin1 = nn.Linear(input_dim, 128)
        self.lin2 = nn.Linear(128, 128)
        self.lin3 = nn.Linear(128, 64)
        self.lin4 = nn.Linear(64, output_dim)
    
    def forward(self, x):
        z1 = self.lin1(x)
        z1 = F.relu(z1)
        z2 = self.lin2(z1)
        z2 = F.relu(z2)
        z3 = self.lin3(z2)
        z3 = F.relu(z3)
        logits = self.lin4(z3)
        return logits
    
