import torch
import torch.nn as nn
import torch.nn.functional as F
from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx
from os import path as osp
from mm_openfgl.utils.metrics import compute_supervised_metrics
import os
import torch
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
import pickle
import numpy as np
from copy import deepcopy
from mm_openfgl.utils.privacy_utils import clip_gradients, add_noise
from mm_openfgl.data.processing import processing    

class NodeClsTask(BaseTask):
    """
    Task class for node classification in a federated learning setup.

    Attributes:
        client_id (int): ID of the client.
        data_dir (str): Directory containing the data.
        args (Namespace): Arguments containing model and training configurations.
        device (torch.device): Device to run the computations on.
        data (object): Data specific to the task.
        model (torch.nn.Module): Model to be trained.
        optim (torch.optim.Optimizer): Optimizer for the model.
        train_mask (torch.Tensor): Mask for the training set.
        val_mask (torch.Tensor): Mask for the validation set.
        test_mask (torch.Tensor): Mask for the test set.
        splitted_data (dict): Dictionary containing split data and DataLoaders.
        processed_data (object): Processed data for training.
    """
    def __init__(self, args, client_id, data, data_dir, device):
        """
        Initialize the NodeClsTask with provided arguments, data, and device.

        Args:
            args (Namespace): Arguments containing model and training configurations.
            client_id (int): ID of the client.
            data (object): Data specific to the task.
            data_dir (str): Directory containing the data.
            device (torch.device): Device to run the computations on.
        """
        super(NodeClsTask, self).__init__(args, client_id, data, data_dir, device)
        
    # def train(self, splitted_data=None):
    #     if self.args.train_mode == "graphclip":
    #         self.graphclip_train(splitted_data)
    #     else:
    #         self.ori_train(splitted_data)
        
    def train(self, splitted_data=None):
        """
        Train the model on the provided or processed data.

        Args:
            splitted_data (dict, optional): Dictionary containing split data and DataLoaders. Defaults to None.
        """
        
        if splitted_data is None:
            splitted_data = self.processed_data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data
        # print(splitted_data["data"].x.shape)
        self.model.train()
        for _ in range(self.args.num_epochs):
            self.optim.zero_grad()
            logits, embedding,_,_ = self._forward(splitted_data["data"])
            self.addition_loss = 0
            loss_train = self.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
            loss_train += self.addition_loss
            # print(loss_train)
            if self.args.dp_mech != "no_dp":
                # clip the gradient of each sample in this batch
                clip_gradients(self.model, loss_train, loss_train.shape[0], self.args.dp_mech, self.args.grad_clip)
            else:

                loss_train.backward()
                
            if self.step_preprocess is not None:
                self.step_preprocess()
            
            self.optim.step()
            if self.args.dp_mech != "no_dp":
                # add noise to parameters
                add_noise(self.args, self.model, loss_train.shape[0])

    def _forward(self, data=None):
        if data is None:
            data = self.processed_data["data"]
        # print(data.x, data.edge_index)
        output = self.model.forward(data)
        if len(output) == 4:
            self.addition_loss = 0
            return output
        else:
            self.addition_loss = output[4]
            return output[0], output[1], output[2], output[3]

    def evaluate(self, splitted_data=None, mute=False):
        """
        Evaluate the model on the provided or processed data.

        Args:
            splitted_data (dict, optional): Dictionary containing split data and DataLoaders. Defaults to None.
            mute (bool, optional): If True, suppress the print statements. Defaults to False.

        Returns:
            dict: Dictionary containing evaluation metrics and results.
        """
        if self.override_evaluate is None:
            if splitted_data is None:
                splitted_data = self.splitted_data # use splitted_data to evaluate model
            else:
                names = ["data", "train_mask", "val_mask", "test_mask"]
                for name in names:
                    assert name in splitted_data
            
            
            eval_output = {}
            self.model.eval()
            with torch.no_grad():
                logits, embedding,_,_ = self._forward(splitted_data["data"])
                loss_train = self.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
                loss_val = self.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["val_mask"])
                loss_test = self.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["test_mask"])

            
            eval_output["embedding"] = embedding
            eval_output["logits"] = logits
            eval_output["loss_train"] = loss_train
            eval_output["loss_val"]   = loss_val
            eval_output["loss_test"]  = loss_test
            
            
            metric_train = compute_supervised_metrics(metrics=self.args.metrics, logits=logits[splitted_data["train_mask"]], labels=splitted_data["data"].y[splitted_data["train_mask"]], suffix="train")
            metric_val = compute_supervised_metrics(metrics=self.args.metrics, logits=logits[splitted_data["val_mask"]], labels=splitted_data["data"].y[splitted_data["val_mask"]], suffix="val")
            metric_test = compute_supervised_metrics(metrics=self.args.metrics, logits=logits[splitted_data["test_mask"]], labels=splitted_data["data"].y[splitted_data["test_mask"]], suffix="test")
            
            eval_output = {**eval_output, **metric_train, **metric_val, **metric_test}
            
            info = ""
            for key, val in eval_output.items():
                try:
                    info += f"\t{key}: {val:.4f}"
                except:
                    continue

            prefix = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
            if not mute:
                print(prefix+info)
            return eval_output

        else:
            return self.override_evaluate(splitted_data, mute)
    
    def loss_fn(self, embedding, logits, label, mask):
        """
        Calculate the loss for the model.

        Args:
            embedding (torch.Tensor): Embeddings from the model.
            logits (torch.Tensor): Logits from the model.
            label (torch.Tensor): Ground truth labels.
            mask (torch.Tensor): Mask to filter the logits and labels.

        Returns:
            torch.Tensor: Calculated loss.
        """
        return self.default_loss_fn(logits[mask], label[mask])
        
    @property
    def default_model(self):
        """
        Get the default model for node and edge level tasks.

        Returns:
            torch.nn.Module: Default model.
        """
        return load_node_edge_level_default_model(self.args, input_dim=self.num_feats, output_dim=self.num_global_classes, v_feat_dim=self.data.v_dim, t_feat_dim=self.data.t_dim, device=self.device,num_nodes=self.num_samples,client_id=self.client_id)
    
    @property
    def default_optim(self):
        """
        Get the default optimizer for the task.

        Returns:
            torch.optim.Optimizer: Default optimizer.
        """
        if self.args.optim == "adam":
            from torch.optim import Adam
            return Adam
    
    @property
    def num_samples(self):
        """
        Get the number of samples in the dataset.

        Returns:
            int: Number of samples.
        """
        return self.data.x.shape[0]
    
    @property
    def num_feats(self):
        """
        Get the number of features in the dataset.

        Returns:
            int: Number of features.
        """
        return self.data.x.shape[1]
    
    @property
    def num_global_classes(self):
        """
        Get the number of global classes in the dataset.

        Returns:
            int: Number of global classes.
        """
        return self.data.num_global_classes
        
    @property
    def default_loss_fn(self):
        """
        Get the default loss function for the task.

        Returns:
            function: Default loss function.
        """
        if self.args.dp_mech != "no_dp":
            return nn.CrossEntropyLoss(reduction="none")
        else:
            return nn.CrossEntropyLoss()
    
    @property
    def default_train_val_test_split(self):
        """
        Get the default train/validation/test split based on the dataset.

        Returns:
            tuple: Default train/validation/test split ratios.
        """
        if self.client_id is None:
            return None


        return self.args.dataset.train_ratio, self.args.dataset.val_ratio, self.args.dataset.test_ratio

        # if len(self.args.dataset) > 1:
        #     name = self.args.dataset[self.client_id]
        # else:
        #     name = self.args.dataset[0]
        
        # if name in ["Cora", "CiteSeer", "PubMed", "CS", "Physics", "Photo", "Computers"]:
        #     return 0.2, 0.4, 0.4
        #     # return 0.7, 0.1, 0.2
        # elif name in ["Chameleon", "Squirrel"]:
        #     return 0.48, 0.32, 0.20
        # elif name in ["ogbn-arxiv"]:
        #     return 0.6, 0.2, 0.2
        # elif name in ["ogbn-products"]:
        #     return 0.1, 0.05, 0.85
        # elif name in ["Roman-empire", "Amazon-ratings", "Tolokers", "Actor", "Questions", "Minesweeper"]:
        #     return 0.5, 0.25, 0.25
        
        
    @property
    def train_val_test_path(self):
        """
        Get the path to the train/validation/test split file.

        Returns:
            str: Path to the split file.
        """

        shot_tag = "full" if getattr(self.args, "k_shot", -1) < 0 else f"kshot_{self.args.k_shot}_hop_{getattr(self.args, 'k_hop', 2)}"
        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, f"node_cls", "default_split", shot_tag)
        else:
            split_dir = f"split_{self.args.train_val_test}" 
            return osp.join(self.data_dir, f"node_cls", split_dir, shot_tag)
    

    def load_train_val_test_split(self):
        """
        Load the train/validation/test split from a file.
        """
        is_single_dataset = isinstance(self.args.dataset_name, str) or len(self.args.dataset_name) == 1
        if self.client_id is None and is_single_dataset: # server
            glb_train = []
            glb_val = []
            glb_test = []
            
            for client_id in range(self.args.num_clients):
                glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{client_id}.pkl")
                glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{client_id}.pkl")
                glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{client_id}.pkl")
                
                with open(glb_train_path, 'rb') as file:
                    glb_train_data = pickle.load(file)
                    glb_train += glb_train_data
                    
                with open(glb_val_path, 'rb') as file:
                    glb_val_data = pickle.load(file)
                    glb_val += glb_val_data
                    
                with open(glb_test_path, 'rb') as file:
                    glb_test_data = pickle.load(file)
                    glb_test += glb_test_data
                
            train_mask = idx_to_mask_tensor(glb_train, self.num_samples).bool()
            val_mask = idx_to_mask_tensor(glb_val, self.num_samples).bool()
            test_mask = idx_to_mask_tensor(glb_test, self.num_samples).bool()
            
        else: # client
            train_path = osp.join(self.train_val_test_path, f"train_{self.client_id}.pt")
            val_path = osp.join(self.train_val_test_path, f"val_{self.client_id}.pt")
            test_path = osp.join(self.train_val_test_path, f"test_{self.client_id}.pt")
            glb_train_path = osp.join(self.train_val_test_path, f"glb_train_{self.client_id}.pkl")
            glb_val_path = osp.join(self.train_val_test_path, f"glb_val_{self.client_id}.pkl")
            glb_test_path = osp.join(self.train_val_test_path, f"glb_test_{self.client_id}.pkl")
            
            if osp.exists(train_path) and osp.exists(val_path) and osp.exists(test_path)\
                and osp.exists(glb_train_path) and osp.exists(glb_val_path) and osp.exists(glb_test_path): 
                train_mask = torch.load(train_path)
                val_mask = torch.load(val_path)
                test_mask = torch.load(test_path)
            else:
                train_mask, val_mask, test_mask = self.local_subgraph_train_val_test_split(self.data, self.args.train_val_test)
                
                if not osp.exists(self.train_val_test_path):
                    os.makedirs(self.train_val_test_path)
                    
                torch.save(train_mask, train_path)
                torch.save(val_mask, val_path)
                torch.save(test_mask, test_path)
                
                is_single = isinstance(self.args.dataset_name, str) or len(self.args.dataset_name) == 1
                if is_single:
                    # map to global
                    glb_train_id = []
                    glb_val_id = []
                    glb_test_id = []
                    for id_train in train_mask.nonzero():
                        glb_train_id.append(self.data.global_map[id_train.item()])
                    for id_val in val_mask.nonzero():
                        glb_val_id.append(self.data.global_map[id_val.item()])
                    for id_test in test_mask.nonzero():
                        glb_test_id.append(self.data.global_map[id_test.item()])
                    with open(glb_train_path, 'wb') as file:
                        pickle.dump(glb_train_id, file)
                    with open(glb_val_path, 'wb') as file:
                        pickle.dump(glb_val_id, file)
                    with open(glb_test_path, 'wb') as file:
                        pickle.dump(glb_test_id, file)
                
        self.train_mask = train_mask.to(self.device)
        self.val_mask = val_mask.to(self.device)
        self.test_mask = test_mask.to(self.device)
        
        
        self.splitted_data = {
            "data": self.data,
            "train_mask": self.train_mask,
            "val_mask": self.val_mask,
            "test_mask": self.test_mask
        }
        
        # processing
        self.processed_data = processing(args=self.args, splitted_data=self.splitted_data, processed_dir=self.data_dir, client_id=self.client_id)
            
    def local_subgraph_train_val_test_split(self, local_subgraph, split, shuffle=True):
        """
        Split the local subgraph into train, validation, and test sets.

        Args:
            local_subgraph (object): Local subgraph to be split.
            split (str or tuple): Split ratios or default split identifier.
            shuffle (bool, optional): If True, shuffle the subgraph before splitting. Defaults to True.

        Returns:
            tuple: Masks for the train, validation, and test sets.
        """
        num_nodes = local_subgraph.x.shape[0]
        k_shot = getattr(self.args, "k_shot", -1)
        if k_shot > 0:
            train_mask = idx_to_mask_tensor([], num_nodes)
            val_mask = idx_to_mask_tensor([], num_nodes)
            test_mask = idx_to_mask_tensor([], num_nodes)
            for class_i in range(local_subgraph.num_global_classes):
                class_i_node_mask = local_subgraph.y == class_i
                class_i_node_list = mask_tensor_to_idx(class_i_node_mask)
                if shuffle:
                    np.random.shuffle(class_i_node_list)
                num_train = min(k_shot, len(class_i_node_list))
                train_nodes = class_i_node_list[:num_train]
                remain_nodes = class_i_node_list[num_train:]
                if split == "default_split":
                    _, val_ratio, test_ratio = self.default_train_val_test_split
                else:
                    _, val_ratio, test_ratio = extract_floats(split)
                num_remaining = len(remain_nodes)
                num_val = int(val_ratio * num_remaining)
                num_test = min(num_remaining - num_val, int(test_ratio * num_remaining))
                val_nodes = remain_nodes[:num_val]
                test_nodes = remain_nodes[num_val:num_val + num_test]
                train_mask += idx_to_mask_tensor(train_nodes, num_nodes)
                val_mask += idx_to_mask_tensor(val_nodes, num_nodes)
                test_mask += idx_to_mask_tensor(test_nodes, num_nodes)
            return train_mask.bool(), val_mask.bool(), test_mask.bool()

        if split == "default_split":
            train_, val_, test_ = self.default_train_val_test_split
        else:
            train_, val_, test_ = extract_floats(split)
        
        train_mask = idx_to_mask_tensor([], num_nodes)
        val_mask = idx_to_mask_tensor([], num_nodes)
        test_mask = idx_to_mask_tensor([], num_nodes)
        for class_i in range(local_subgraph.num_global_classes):
            class_i_node_mask = local_subgraph.y == class_i
            num_class_i_nodes = class_i_node_mask.sum()
            
            class_i_node_list = mask_tensor_to_idx(class_i_node_mask)
            if shuffle:
                np.random.shuffle(class_i_node_list)
            train_mask += idx_to_mask_tensor(class_i_node_list[:int(train_ * num_class_i_nodes)], num_nodes)
            val_mask += idx_to_mask_tensor(class_i_node_list[int(train_ * num_class_i_nodes) : int((train_+val_) * num_class_i_nodes)], num_nodes)
            test_mask += idx_to_mask_tensor(class_i_node_list[int((train_+val_) * num_class_i_nodes): min(num_class_i_nodes, int((train_+val_+test_) * num_class_i_nodes))], num_nodes)
        
        
        train_mask = train_mask.bool()
        val_mask = val_mask.bool()
        test_mask = test_mask.bool()
        return train_mask, val_mask, test_mask

    def gft_train(self):
        pass

    def graphclip_train(self):
        if splitted_data is None:
            splitted_data = self.processed_data # use processed_data to train model
        else:
            names = ["data", "train_mask", "val_mask", "test_mask"]
            for name in names:
                assert name in splitted_data

        self.model.train()
        for _ in range(self.args.num_epochs):
            self.optim.zero_grad()
            logits, embedding, vision_embedding, text_embedding = self.model.forward(splitted_data["data"])
            
            vision_embedding = vision_embedding / (vision_embedding.norm(dim=1, keepdim=True)+1e-8)
            text_embedding = text_embedding / (text_embedding.norm(dim=1, keepdim=True)+1e-8)

            loss_train = self.loss_fn(embedding, logits, splitted_data["data"].y, splitted_data["train_mask"])
            loss_align = self.graphclip_loss_fn(vision_embedding, text_embedding, splitted_data["train_mask"])
            
            loss = loss_train + loss_align

            if self.args.dp_mech != "no_dp":
                # clip the gradient of each sample in this batch
                clip_gradients(self.model, loss, loss.shape[0], self.args.dp_mech, self.args.grad_clip)
            else:
                loss.backward()
            
            if self.step_preprocess is not None:
                self.step_preprocess()
            
            self.optim.step()
            if self.args.dp_mech != "no_dp":
                # add noise to parameters
                add_noise(self.args, self.model, loss.shape[0])


    def graphclip_loss_fn(self,v_emb, t_emb, mask):
        v = v_emb[mask]
        t = t_emb[mask]
        logits_pos = (v * t).sum(dim=1)
        random_t = t[(torch.arange(t.size(0)) + torch.randint(low=1, high=t.size(0), size=(1,))).squeeze() % t.size(0)]
        logits_neg = (v * random_t).sum(dim=1)
        # print(logits_pos.shape, logits_neg.shape)
        logits = torch.cat([logits_pos, logits_neg], dim=0)

        labels = torch.cat([torch.ones(v.size(0)), torch.zeros(v.size(0))], dim=0).to(self.device)
        loss = self.default_loss_fn(logits, labels)
        return loss

    
    