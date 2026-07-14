
import torch
import torch.nn as nn
import torch.nn.functional as F
from copy import deepcopy
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fml.fml_config import config
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise
class FMLClient(BaseClient):
    """
    FMLClient implements the client-side logic for the Federated Mutual Learning (FML)
    algorithm. Each client maintains both a local model and a "meme" (shared) model.
    Training uses mutual KL divergence between local and meme model predictions.
    Only the meme model parameters are communicated with the server.
    """
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the FMLClient.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(FMLClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        
        if args.task not in ("g2text", "g2image"):
            self.task.train = self.mul_train

    @staticmethod
    def _detach_state_dict(model: nn.Module):
        return {name: param.detach().clone() for name, param in model.state_dict().items()}

    def _load_compatible_state(self, target_model: nn.Module, source_state: dict):
        target_state = target_model.state_dict()
        loaded = []
        for name, tensor in source_state.items():
            if name in target_state and target_state[name].shape == tensor.shape:
                target_state[name] = tensor.to(target_state[name].device, dtype=target_state[name].dtype)
                loaded.append(name)
        target_model.load_state_dict(target_state, strict=False)
        return loaded
        
    def initialize(self, global_model):
        self.task.meme_model = deepcopy(self.task.model)
        self._load_compatible_state(self.task.meme_model, self._detach_state_dict(global_model))
        self.task.optim_meme = self.task.default_optim(self.task.meme_model.parameters(), lr=self.args.lr, weight_decay=self.args.weight_decay)


        

    def execute(self):
        """
        Loads the aggregated meme model from the server and performs mutual learning
        training between the local model and the meme model.
        """
        with torch.no_grad():
            self._load_compatible_state(self.task.meme_model, self.message_pool["server"]["weight"])
        self.task.train()

    def send_message(self):
        """
        Sends the meme model state dict and sample count to the server. Only the
        meme model (not the local model) is shared.
        """
        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "weight": self._detach_state_dict(self.task.meme_model)
            }

    def mul_train(self,splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.processed_data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data
        KL_Loss = nn.KLDivLoss(reduction='batchmean')
        Softmax = nn.Softmax(dim=1)
        LogSoftmax = nn.LogSoftmax(dim=1)

        self.task.model.train()
        self.task.meme_model.train()
        if self.args.task == "modal_retrieval" and hasattr(self.task, "retrieval_model"):
            self.task.retrieval_model.train()
        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            if self.args.task == "modal_retrieval" and hasattr(self.task, "optim_retrieval"):
                self.task.optim_retrieval.zero_grad()
            logits, embedding, v_emb, t_emb = self.task._forward(splitted_data["data"])
            logits_meme, embedding_meme, v_meme, t_meme = self.task.meme_model.forward(splitted_data["data"])

            if self.args.task == "modal_match":
                ce_local, _, _ = self.task.loss_fn(v_emb, t_emb, splitted_data["train_mask"])
                ce_meme, _, _ = self.task.loss_fn(v_meme, t_meme, splitted_data["train_mask"])
            elif self.args.task == "modal_retrieval":
                proj_t, proj_v = self.task.retrieval_model(v_emb, t_emb)
                proj_t_m, proj_v_m = self.task.retrieval_model(v_meme, t_meme)
                ce_local = self.task.info_nce_loss(proj_v, proj_t, splitted_data["train_mask"])
                ce_meme = self.task.info_nce_loss(proj_v_m, proj_t_m, splitted_data["train_mask"])
            elif self.args.task == "modal_align":
                margin_lo = getattr(self.args, "align_margin_lo", 0.55)
                margin_hi = getattr(self.args, "align_margin_hi", 0.80)
                mask = splitted_data["train_mask"]
                v_l = F.normalize(v_emb[mask], p=2, dim=1)
                t_l = F.normalize(t_emb[mask], p=2, dim=1)
                cos_l = (v_l * t_l).sum(dim=1)
                ce_local = F.relu(margin_lo - cos_l).mean() + F.relu(cos_l - margin_hi).mean()
                v_m = F.normalize(v_meme[mask], p=2, dim=1)
                t_m = F.normalize(t_meme[mask], p=2, dim=1)
                cos_m = (v_m * t_m).sum(dim=1)
                ce_meme = F.relu(margin_lo - cos_m).mean() + F.relu(cos_m - margin_hi).mean()
            else:
                ce_local = self.task.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
                ce_meme = self.task.loss_fn(embedding_meme, logits_meme, splitted_data["data"].y, splitted_data["train_mask"])

            kl_local = KL_Loss(LogSoftmax(logits[splitted_data["train_mask"]]), Softmax(logits_meme[splitted_data["train_mask"]].detach()))
            kl_meme = KL_Loss(LogSoftmax(logits_meme[splitted_data["train_mask"]]), Softmax(logits[splitted_data["train_mask"]].detach()))
            loss_local = config["alpha"] * ce_local + (1 - config["alpha"]) * kl_local
            loss_meme = config["beta"] * ce_meme + (1 - config["beta"]) * kl_meme
            if self.args.dp_mech != "no_dp":
                clip_gradients(self.task.model, loss_local, loss_local.shape[0], self.args.dp_mech, self.args.grad_clip)
                clip_gradients(self.task.meme_model, loss_meme, loss_meme.shape[0], self.args.dp_mech, self.args.grad_clip)
            else:
                loss_local.backward()
                loss_meme.backward()

            if self.task.step_preprocess is not None:
                self.task.step_preprocess()

            self.task.optim.step()
            self.task.optim_meme.step()
            if self.args.task == "modal_retrieval" and hasattr(self.task, "optim_retrieval"):
                self.task.optim_retrieval.step()
            if self.args.dp_mech != "no_dp":
                add_noise(self.args, self.task.model, loss_local.shape[0])
                add_noise(self.args, self.task.meme_model, loss_meme.shape[0])

        
        
