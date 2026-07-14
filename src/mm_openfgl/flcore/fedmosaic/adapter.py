import torch
import torch.nn as nn


class PQLogitAdapter(nn.Module):
    def __init__(self, num_classes, rank, seed):
        super().__init__()
        self.num_classes = num_classes
        self.rank = rank
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            a = torch.empty((rank, num_classes))
            b = torch.empty((num_classes, rank))
        nn.init.orthogonal_(a)
        nn.init.orthogonal_(b)
        self.A = nn.Parameter(a, requires_grad=False)
        self.B = nn.Parameter(b, requires_grad=False)
        self.P = nn.Parameter(torch.eye(rank))
        self.Q = nn.Parameter(torch.zeros(rank))

    def forward(self, logits):
        if logits.numel() == 0:
            return logits
        z = torch.matmul(self.A, logits.t())
        z = torch.matmul(self.P, z) + self.Q.view(-1, 1)
        out = torch.matmul(self.B, z)
        return out.t()


class FedMosaicModelWrapper(nn.Module):
    def __init__(self, base_model, num_classes, rank, beta_init, seed):
        super().__init__()
        self.base_model = base_model
        self.local_adapter = PQLogitAdapter(num_classes, rank, seed)
        self.global_adapter = PQLogitAdapter(num_classes, rank, seed)
        for param in self.global_adapter.parameters():
            param.requires_grad = False
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float))

    def forward(self, data, *args, **kwargs):
        outputs = self.base_model(data, *args, **kwargs)
        if isinstance(outputs, (list, tuple)):
            logits = outputs[0]
            adapted = self._apply_adapters(logits)
            return (adapted,) + tuple(outputs[1:])
        return self._apply_adapters(outputs)

    def _apply_adapters(self, logits):
        beta = torch.sigmoid(self.beta)
        local_delta = self.local_adapter(logits)
        global_delta = self.global_adapter(logits)
        return logits + (1.0 - beta) * local_delta + beta * global_delta
