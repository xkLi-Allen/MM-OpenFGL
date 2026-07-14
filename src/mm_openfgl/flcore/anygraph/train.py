import torch as t
from mm_openfgl.utils.basic_utils import save_model

class AnyGraphTrain:
    def __init__(self, model, data_loader):
        self.model = model
        self.data_loader = data_loader
        self.optimizer = t.optim.Adam(model.parameters(), lr=args.lr)

    def train(self):
        self.model.train()
        for epoch in range(args.epoch):
            for data in self.data_loader:
                data = {k: v.cuda() for k, v in data.items()}
                self.optimizer.zero_grad()
                output = self.model(data['x'])
                loss = F.cross_entropy(output.mean(dim=0), data['y'])
                loss.backward()
                self.optimizer.step()

    def validate(self):
        self.model.eval()
        total_loss = 0
        with t.no_grad():
            for data in self.data_loader:
                data = {k: v.cuda() for k, v in data.items()}
                output = self.model(data['x'])
                loss = F.cross_entropy(output.mean(dim=0), data['y'])
                total_loss += loss.item()
        return total_loss / len(self.data_loader)