import torch
import torch.nn as nn
import numpy as np
from copy import deepcopy
import torch.nn.functional as F
from mm_openfgl.flcore.base import BaseClient
from mm_openfgl.flcore.fedkd.fedkd_config import config
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise

class FedKDClient(BaseClient):
    """
    FedKDClient implements the client-side logic for the Federated Knowledge Distillation (FedKD)
    algorithm. Each client maintains a lightweight student model and a deep teacher model (12 layers).
    Training uses mutual knowledge distillation with bidirectional KL divergence and MSE embedding
    alignment between student and teacher. Communication efficiency is achieved through SVD-based
    compression of student model updates, controlled by an energy threshold that increases over rounds.

    Attributes:
        latest_local_student_para (dict): Latest student model parameters stored as numpy arrays.
        task.teacher_model: Deep teacher model (12 layers) for mutual distillation.
    """
    
    def __init__(self, args, client_id, data, data_dir, message_pool, device):
        """
        Initializes the FedKDClient with a student model and a deep teacher model.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the client's task.
            data_dir (str): Directory containing the data.
            message_pool (object): Pool for managing messages between client and server.
            device (torch.device): Device to run the computations on.
        """
        super(FedKDClient, self).__init__(args, client_id, data, data_dir, message_pool, device)
        self.latest_local_student_para = {name:para.detach().cpu().numpy() for name,para in self.task.model.named_parameters()}
        temp_args = deepcopy(self.args)
        temp_args.num_layers = 12
        self.task.teacher_model = load_node_edge_level_default_model(temp_args, input_dim=self.task.num_feats, output_dim=self.task.num_global_classes, v_feat_dim=self.task.data.v_dim, t_feat_dim=self.task.data.t_dim, device=self.device,num_nodes=self.task.num_samples,client_id=self.client_id)
        self.task.teacher_model = self.task.teacher_model.to(self.device)
        self.task.optim = self.task.default_optim([
            {'params': self.task.model.parameters(),'lr':self.args.lr, 'weight_decay':self.args.weight_decay},
            {'params': self.task.teacher_model.parameters(),'lr':self.args.lr, 'weight_decay':self.args.weight_decay}
        ])
        self.task.loss_fn = self.get_custom_loss_fn()
    def execute(self):
        """
        Executes the FedKD local training process. Applies the SVD-compressed aggregated update
        from the server to the student model, then performs mutual distillation training
        between the student and teacher models.
        """
        with torch.no_grad():
            if self.message_pool["server"]["aggregated_para"]:
                aggregated_para = self.message_pool["server"]["aggregated_para"]
                for name in aggregated_para:
                    if len(aggregated_para[name])==3:
                        aggregated_para[name]=aggregated_para[name][0]*aggregated_para[name][1]@aggregated_para[name][2]
                for name in aggregated_para:
                    for name2 in self.task.model.state_dict():
                        if name in name2:
                            # print(type(self.latest_local_student_para[name]), type(aggregated_para[name]))
                            # print(self.task.model.state_dict()[name].shape)
                            self.task.model.state_dict()[name] = (self.latest_local_student_para[name] + aggregated_para[name])
                self.latest_local_student_para={name:para.detach().cpu().numpy() for name,para in self.task.model.named_parameters()}

        self.task.train()
        # for name in self.latest_local_student_para:
        #     print(self.task.model.state_dict()[name].detach().cpu().numpy(),self.latest_local_student_para[name])

    def send_message(self):
        """
        Computes the student model update (delta), applies SVD-based compression using
        an energy threshold, and sends the compressed update to the server.
        """

        energy=config["tmin"]+((1+self.message_pool["round"])/self.args.num_rounds)*(config["tmax"]-config["tmin"])
        student_update = {}
        compressed_student_update = {}
        for name in self.latest_local_student_para:
            
            student_update[name]=self.task.model.state_dict()[name].detach().cpu().numpy()-self.latest_local_student_para[name]
            if len(student_update[name].shape)>1 and 'embeddings' not in name:
                
                u, sigma, v = np.linalg.svd(student_update[name], full_matrices=False)
                # print(name,u.shape,sigma.shape,v.shape)
                threshold=0
                if np.sum(np.square(sigma))==0:
                    compressed_student_update[name]=student_update[name]
                    # print(student_update[name].shape)
                else:
                    for singular_value_num in range(len(sigma)):
                        if np.sum(np.square(sigma[:singular_value_num]))>energy*np.sum(np.square(sigma)):
                            threshold=singular_value_num
                            break
                    u=u[:,:threshold]
                    sigma=sigma[:threshold]
                    v=v[:threshold,:]
                    compressed_student_update[name]=[u,sigma,v]
            elif 'embeddings' not in name:
                compressed_student_update[name]=student_update[name]

        self.message_pool[f"client_{self.client_id}"] = {
                "num_samples": self.task.num_samples,
                "compressed_update": compressed_student_update
            }
    def get_custom_loss_fn(self):
        """
        Returns a custom loss function for mutual knowledge distillation. Combines cross-entropy
        loss for both student and teacher, MSE embedding alignment, and bidirectional KL divergence
        between student and teacher logits.

        Returns:
            function: A custom loss function for student-teacher mutual distillation.
        """
        def custom_loss_fn(embedding, logits, label, mask):
            mse_loss = nn.MSELoss()
            kl_loss = nn.KLDivLoss(reduction='batchmean')
            ce_loss = nn.CrossEntropyLoss()
            self.task.teacher_model.train()
            if self.args.task == "link_pred":
                from mm_openfgl.task.link_pred import compute_edge_logits
                logits_tea, embedding_tea,_,_ = self.task.teacher_model.forward(self.task.splitted_data["forward_data"])
                logits_tea = compute_edge_logits(embedding_tea, self.task.splitted_data["merged_edge_index"])
                loss_stu = ce_loss(logits[mask], label[mask])
                loss_tea = ce_loss(logits_tea[mask], label[mask])
                logits = logits.unsqueeze(-1)
                logits_tea = logits_tea.unsqueeze(-1)
                logits_ = 1.0- logits
                logits_tea_ = 1.0- logits_tea
                logits = torch.cat([logits_,logits],dim=-1)
                logits_tea = torch.cat([logits_tea_,logits_tea],dim=-1)
            else:
                logits_tea, embedding_tea,_,_ = self.task.teacher_model.forward(self.task.splitted_data["data"])
                loss_stu = ce_loss(logits[mask], label[mask])
                loss_tea = ce_loss(logits_tea[mask], label[mask])
            loss_mse = mse_loss(embedding,embedding_tea)/(loss_stu+loss_tea)
            loss1 = kl_loss(F.log_softmax(logits,dim=1),F.softmax(logits_tea,dim=1))/(loss_stu+loss_tea)
            loss2 = kl_loss(F.log_softmax(logits_tea,dim=1),F.softmax(logits,dim=1))/(loss_stu+loss_tea)
            loss_s = loss_stu + loss_mse +loss1
            loss_t = loss_tea + loss_mse + loss2
            loss = loss_s + loss_t
            return loss
        return custom_loss_fn
    
    def kd_train(self,splitted_data=None):
        if splitted_data is None:
            splitted_data = self.task.processed_data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data
        
        self.task.model.train()
        self.task.teacher_model.train()
        mse_loss = nn.MSELoss()
        kl_loss = nn.KLDivLoss(reduction='batchmean')
        for _ in range(self.args.num_epochs):
            self.task.optim.zero_grad()
            logits_stu, embedding_stu,_,_ = self.task.model.forward(splitted_data["data"])
            logits_tea, embedding_tea,_,_ = self.task.teacher_model.forward(splitted_data["data"])
            loss_stu = self.task.loss_fn(embedding_stu, logits_stu, splitted_data["data"].y, splitted_data["train_mask"])
            loss_tea = self.task.loss_fn(embedding_tea, logits_tea, splitted_data["data"].y, splitted_data["train_mask"])
            loss_mse = mse_loss(embedding_stu,embedding_tea)/(loss_stu+loss_tea)

            loss1 = kl_loss(F.log_softmax(logits_stu,dim=1),F.softmax(logits_tea,dim=1))/(loss_stu+loss_tea)
            loss2 = kl_loss(F.log_softmax(logits_tea,dim=1),F.softmax(logits_stu,dim=1))/(loss_stu+loss_tea)
            # print(loss1,loss2)
            loss_s = loss_stu + loss_mse +loss1
            loss_t = loss_tea + loss_mse + loss2
            loss = loss_s + loss_t

            if self.args.dp_mech != "no_dp":
                # clip the gradient of each sample in this batch
                clip_gradients(self.model, loss_s, loss.shape[0], self.args.dp_mech, self.args.grad_clip)
            else:
                loss.backward()

            if self.task.step_preprocess is not None:
                self.task.step_preprocess()
            
            self.task.optim.step()
            if self.args.dp_mech != "no_dp":
                # add noise to parameters
                add_noise(self.args, self.model, loss_s.shape[0])
                add_noise(self.args, self.teacher_model, loss_t.shape[0])
        
        
        