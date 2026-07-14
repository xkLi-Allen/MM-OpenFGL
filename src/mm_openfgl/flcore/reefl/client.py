
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient



class ReeflClient(BaseClient):
    """
    ReeflClient implements the client-side logic for the REEFL (Resource-Efficient
    Early-Exit FL) algorithm. Adds an early_exit linear classifier on intermediate
    embeddings. Training uses the main CE loss on the deepest exit, KL distillation
    from deep to earlier exits, and negative margin loss for confidence calibration.
    """
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        super(ReeflClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.early_exit = nn.Linear(self.args.hid_dim, self.task.num_global_classes).to(self.device)

    def initialize(self,global_model):
        self.task.load_custom_model(global_model)

    def execute(self):
        with torch.no_grad():
            for (local_param, global_param) in zip(self.task.model.parameters(), self.message_pool["server"]["weight"]):
                local_param.data.copy_(global_param)
        
        self.task.model.train()
        self.early_exit.train()
        optimizer = self.task.default_optim([
            {'params': self.task.model.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay},
            {'params': self.early_exit.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}
        ])
        kd_loss_fn = nn.KLDivLoss(reduction='batchmean')
        target_mask = self.task.processed_data["train_mask"]
        labels = self.task.processed_data["data"].y
        for epoch in range(self.args.num_epochs):
            optimizer.zero_grad()
            # forward once to reuse embeddings for all exits
            emb_list = self.task.model.forward(self.task.processed_data["data"], return_embs=True)
            deepest_emb = emb_list[-1]
            # main CE on deepest exit
            logits_deep = self.early_exit(deepest_emb)
            loss_train = self.task.loss_fn(deepest_emb, logits_deep, labels, target_mask)

            # auxiliary exits use same deepest teacher logits
            loss_kd = 0.0
            for emb in emb_list[:-1]:
                logits = self.early_exit(emb)
                loss_kd += kd_loss_fn(
                    F.log_softmax(logits[target_mask], dim=1),
                    F.softmax(logits_deep[target_mask].detach(), dim=1)
                )

            # encourage margin between correct and incorrect classes on deepest exit
            margin = (logits_deep[target_mask].max(dim=1).values - logits_deep[target_mask].median(dim=1).values).mean()
            loss = loss_train + loss_kd * 0.5 - 0.05 * margin
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.task.model.parameters()) + list(self.early_exit.parameters()), 0.5)
            optimizer.step()

    def send_message(self):
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": list(self.task.model.parameters()),
                "early_exit": list(self.early_exit.parameters())
            }
