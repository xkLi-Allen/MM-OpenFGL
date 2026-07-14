import torch as t
from torch import nn
import torch.nn.functional as F
from params import args


class Expert(nn.Module):
    def __init__(self):
        super(Expert, self).__init__()
        self.layer = nn.Linear(args.latdim, args.latdim)

    def forward(self, x):
        return self.layer(x)


class AnyGraph(nn.Module):
    def __init__(self):
        super(AnyGraph, self).__init__()
        self.experts = nn.ModuleList([Expert() for _ in range(args.expert_num)]).cuda()
        self.opts = [t.optim.Adam(e.parameters(), lr=args.lr, weight_decay=0) for e in self.experts]

    def forward(self, x):
        outputs = []
        for expert in self.experts:
            outputs.append(expert(x))
        return t.stack(outputs, dim=0)

    def assign_experts(self, handlers):
        pass

    def save_model(self, path):
        t.save(self.state_dict(), path)

    def load_model(self, path):
        self.load_state_dict(t.load(path))