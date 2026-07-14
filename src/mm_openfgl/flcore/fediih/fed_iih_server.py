import time
import numpy as np
import torch
from collections import OrderedDict, defaultdict

from mm_openfgl.flcore.base import BaseServer
from .fed_iih_disen import DisentangledGNN
from .fed_iih_utils import js_divergence


class FedIIHServer(BaseServer):
    """
    FedIIH server-side implementation:
    - receive local weights and VAE statistics
    - compute semantic/structural similarity matrices
    - perform standard FedAvg update on global model
    - generate personalized weights for each client
    """

    def __init__(self, args, global_data, data_dir, message_pool, device):
        super().__init__(args, global_data, data_dir, message_pool, device, personalized=True)

        # g2text / g2image: keep the same backbone as clients (from load_task); do not replace with DisentangledGNN.
        if args.task not in ("g2text", "g2image"):
            self.task.load_custom_model(
                DisentangledGNN(
                    nfeat=self.task.num_feats,
                    nclass=self.task.num_global_classes,
                    args=args,
                )
            )

        self.Alpha_mu = None
        self.Beta_mu = None
        self.personalized_dict = {}

    # ------------------------------------------------------------------
    def send_message(self):
        if self.args.task in ("g2text", "g2image"):
            self.message_pool["server"] = {
                "weight": [p.detach().cpu() for p in self.task.model.parameters()],
            }
            return

        server_msg = {"weight": [p.detach().cpu() for p in self.task.model.parameters()]}

        if self.Alpha_mu is not None:
            server_msg["Alpha_mu"] = self.Alpha_mu
        if self.Beta_mu is not None:
            server_msg["Beta_mu"] = self.Beta_mu

        # include personalized weights for the clients with cached personalized state
        if self.personalized_dict:
            for cid, pers_sd in self.personalized_dict.items():
                weight_list = [pers_sd[name].detach().cpu() for name, _ in self.task.model.named_parameters()]
                server_msg[f"personalized_{cid}"] = weight_list

        self.message_pool["server"] = server_msg

    # ------------------------------------------------------------------
    def execute(self):
        sampled_clients = self.message_pool["sampled_clients"]
        n_connected = len(sampled_clients)
        t0 = time.time()

        if self.args.task in ("g2text", "g2image"):
            with torch.no_grad():
                num_tot_samples = sum(
                    self.message_pool[f"client_{cid}"]["num_samples"] for cid in sampled_clients
                )
                for it, client_id in enumerate(sampled_clients):
                    weight = self.message_pool[f"client_{client_id}"]["num_samples"] / num_tot_samples
                    for (local_param, global_param) in zip(
                        self.message_pool[f"client_{client_id}"]["weight"], self.task.model.parameters()
                    ):
                        if it == 0:
                            global_param.data.copy_(weight * local_param.to(self.device))
                        else:
                            global_param.data += weight * local_param.to(self.device)
            print(f"[FedIIHServer] g2text/g2image FedAvg update in {time.time()-t0:.2f}s")
            return

        local_weights = []
        local_sizes = []
        mu_n_list, logvar_n_list = [], []
        mu_e_list, logvar_e_list = [], []

        for cid in sampled_clients:
            msg = self.message_pool[f"client_{cid}"]

            local_weights.append(msg["weight"])
            local_sizes.append(msg["num_samples"])

            mu_n_list.append(msg["z_mu_n"])
            logvar_n_list.append(msg["z_logvar_n"])
            mu_e_list.append(msg["z_mu_e"])
            logvar_e_list.append(msg["z_logvar_e"])

        mu_n = np.stack(mu_n_list)
        logvar_n = np.stack(logvar_n_list)
        mu_e = np.stack(mu_e_list)
        logvar_e = np.stack(logvar_e_list)

        # Update global prototypes
        self.Alpha_mu = np.sum(mu_e, axis=0) / (n_connected + 0.25)
        self.Beta_mu = np.sum(mu_n, axis=0) / (n_connected + 0.25)

        # Compute JS similarity matrices
        sim_n = np.zeros((n_connected, n_connected))
        sim_e = np.zeros((n_connected, n_connected))

        for i in range(n_connected):
            for j in range(n_connected):
                sim_n[i, j] = 1 - js_divergence(mu_n[i], logvar_n[i], mu_n[j], logvar_n[j]) / np.log(2)
                sim_e[i, j] = 1 - js_divergence(mu_e[i], logvar_e[i], mu_e[j], logvar_e[j]) / np.log(2)

        sim_n = sim_n / sim_n.sum(axis=1, keepdims=True)
        sim_e = sim_e / sim_e.sum(axis=1, keepdims=True)

        # FedAvg global update
        ratio = np.array(local_sizes) / np.sum(local_sizes)

        agg_params = defaultdict(lambda: 0.0)
        for k, cid in enumerate(sampled_clients):
            for (name, _), tensor in zip(self.task.model.named_parameters(), local_weights[k]):
                agg_params[name] = agg_params[name] + tensor * ratio[k]

        with torch.no_grad():
            for name, param in self.task.model.named_parameters():
                param.data.copy_(agg_params[name].to(self.device))

        # Personalized aggregation
        global_sd = self.task.model.state_dict()
        local_sds = [
            OrderedDict((name, tensor.clone()) for (name, _), tensor in zip(self.task.model.named_parameters(), w))
            for w in local_weights
        ]

        personalized_dict = {}

        for idx, cid in enumerate(sampled_clients):
            pers_sd = OrderedDict()
            r_sem = sim_n[idx]
            r_str = sim_e[idx]

            for name, global_val in global_sd.items():
                if name in ["pca.weight", "clf.weight"]:
                    W_sem = sum(local_sds[j][name] * r_sem[j] for j in range(n_connected))
                    W_str = sum(local_sds[j][name] * r_str[j] for j in range(n_connected))

                    half = W_sem.shape[1] // 2
                    sem_part = W_sem[:, :half]
                    str_part = W_str[:, half:]
                    pers_sd[name] = torch.cat([sem_part, str_part], dim=1)

                elif name == "pca.bias":
                    b_sem = sum(local_sds[j][name] * r_sem[j] for j in range(n_connected))
                    b_str = sum(local_sds[j][name] * r_str[j] for j in range(n_connected))
                    half = b_sem.shape[0] // 2
                    pers_sd[name] = torch.cat([b_sem[:half], b_str[half:]], dim=0)

                else:
                    pers_sd[name] = global_val.clone()

            personalized_dict[cid] = pers_sd

        self.personalized_dict = personalized_dict

        print(f"[FedIIHServer] Updated global & personalized models in {time.time()-t0:.2f}s")
