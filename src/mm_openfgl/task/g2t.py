import os
import pickle
import time
from collections import OrderedDict
from os import path as osp

import numpy as np
import torch
import torch.nn as nn
from torchmetrics.text import BLEUScore, ROUGEScore
from transformers import AutoTokenizer, get_constant_schedule_with_warmup

from mm_openfgl.task.base import BaseTask
from mm_openfgl.utils.task_utils import load_node_edge_level_default_model
from mm_openfgl.utils.basic_utils import extract_floats, idx_to_mask_tensor, mask_tensor_to_idx, AverageMeter, Summary
from mm_openfgl.data.processing import processing
from mm_openfgl.configs.config import load_yaml_to_namespace
from mm_openfgl.model.self_attention_model import SelfAttentionModel

class G2TextTask(BaseTask):
    def __init__(self, args, client_id, data, data_dir, device):
        super(G2TextTask, self).__init__(args, client_id, data, data_dir, device)
        self._train_model = None

    @staticmethod
    def _ensure_pad_token(tokenizer):
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

    def train(self):
        tokenizer = AutoTokenizer.from_pretrained(self.args.task_config.generation_model, use_fast=False)
        self._ensure_pad_token(tokenizer)
        model = SelfAttentionModel(self.args, tokenizer, self.model)
        if self.args.task_config.fp16:
            model = model.float()
        elif self.args.task_config.bf16:
            model = model.bfloat16()

        lr = self.args.task_config.learning_rate
        wd = getattr(self.args.task_config, 'weight_decay', 0.01)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

        warmup_steps = max(1, min(50, self.args.task_config.steps_per_epoch // 5))
        scheduler = get_constant_schedule_with_warmup(optimizer, warmup_steps)

        best_metric = -1.0
        best_state_dict = None
        self._train_model = model
        for epoch in range(self.args.num_epochs):
            self.train_loop(self.loader["train_loader"], model, optimizer, scheduler, device=self.device)

            metrics = self.evaluate_loop(self.loader["val_loader"], model, tokenizer, epoch, device=self.device)
            rougeL = metrics["rougeL"]
            print(f"Epoch {epoch}: Val ROUGE-L={rougeL:.4f}  BLEU@4={metrics['bleu4']:.4f}")
            if rougeL > best_metric:
                best_metric = rougeL
                best_state_dict = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                save_dir = osp.join(self.args.task_config.save_dir, self.args.task_config.run_name, self.args.dataset.name)
                os.makedirs(save_dir, exist_ok=True)
                stripped_state_dict = OrderedDict(
                    sorted((k, v) for k, v in best_state_dict.items()
                           if '.text_model' not in k and '.visual_model' not in k)
                )
                torch.save({
                    'epoch': epoch,
                    'best_rougeL': rougeL,
                    'state_dict': stripped_state_dict,
                    'optimizer': optimizer.state_dict(),
                }, osp.join(save_dir, f'client_{self.client_id}_best_model.pth'))

        if best_state_dict is not None:
            model.load_state_dict(best_state_dict)
            print(f"Restored best model (ROUGE-L: {best_metric:.4f})")

    def train_loop(self, loader, model, optimizer, scheduler, device):
        model = model.to(device)
        model.train()
        grad_clip = getattr(self.args.task_config, 'grad_clip', 1.0)

        for step, batch in enumerate(loader):
            if step >= self.args.task_config.steps_per_epoch:
                break
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss

            optimizer.zero_grad()
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if scheduler:
                scheduler.step()
            if step % 20 == 0:
                print(f"  [Train] step {step}/{self.args.task_config.steps_per_epoch}  loss={loss.item():.4f}  lr={optimizer.param_groups[0]['lr']:.2e}")
    
    def _forward(self, data=None):
        """Compatibility method for FL algorithms (FML, S2FGL, etc.) that expect
        task._forward(data) -> (logits, embedding, v_emb, t_emb).
        Runs the base GNN model on the graph data."""
        if data is None:
            data = self.processed_data["data"]
        data = data.to(self.device)
        self.model.train()
        try:
            result = self.model(data)
        except TypeError:
            n = data.x.size(0)
            dummy = torch.zeros(n, self.args.hid_dim, device=self.device)
            return dummy, dummy, dummy, dummy
        if isinstance(result, tuple):
            logits, embedding = result[0], result[1]
            v_emb = result[2] if len(result) > 2 else embedding
            t_emb = result[3] if len(result) > 3 else embedding
        else:
            logits = result
            embedding = logits
            v_emb = t_emb = logits
        return logits, embedding, v_emb, t_emb

    def evaluate(self, splitted_data=None, mute=False):
        """Evaluate on the validation set and return metrics compatible with FGLTrainer."""
        result = {"rougeL": 0.0, "bleu4": 0.0}

        if hasattr(self, '_train_model') and self._train_model is not None:
            tokenizer = AutoTokenizer.from_pretrained(self.args.task_config.generation_model, use_fast=False)
            self._ensure_pad_token(tokenizer)
            metrics = self.evaluate_loop(self.loader["val_loader"], self._train_model, tokenizer, 0, self.device, prefix="val")
            result.update(metrics)

        if not mute:
            tag = f"[client {self.client_id}]" if self.client_id is not None else "[server]"
            print(f"{tag}\trougeL={result['rougeL']:.4f}  bleu4={result['bleu4']:.4f}")

        try:
            self.model.eval()
            with torch.no_grad():
                fwd = self.model(self.data.to(self.device))
                emb = fwd[1] if isinstance(fwd, tuple) and len(fwd) > 1 else fwd
                if isinstance(emb, torch.Tensor):
                    result["embedding"] = emb.detach()
        except Exception:
            pass
        if "embedding" not in result:
            result["embedding"] = torch.zeros(self.num_samples, self.args.hid_dim, device=self.device)

        return result

    def evaluate_loop(self, loader, model, tokenizer, epoch, device, prefix="val"):
        self._ensure_pad_token(tokenizer)
        tokenizer.padding_side = 'left'
        model = model.to(device)
        bleu_scorers = [BLEUScore(n_gram=i, smooth=True) for i in [1, 2, 3, 4]]
        rouge_scorer = ROUGEScore()
        is_decoder_only = self.args.task_config.decoder_only

        if prefix == 'test':
            max_steps = len(loader)
        else:
            max_steps = min(self.args.task_config.val_steps_per_epoch, len(loader))

        model.eval()
        with torch.no_grad():
            all_generated_captions = []
            all_gt_captions = []
            for step, batch in enumerate(loader):
                if step >= max_steps:
                    break
                batch = {k: v.to(device) for k, v in batch.items()}

                enc_ids = batch["input_ids"][:, :self.args.task_config.max_input_length].contiguous()
                enc_mask = batch["attention_mask"][:, :self.args.task_config.max_input_length].contiguous()
                gen_kwargs = {
                    "images": batch.get("images"),
                    "image_positions": batch.get("image_positions"),
                    "neighbor_input_ids": batch.get("neighbor_input_ids"),
                    "neighbor_attention_mask": batch.get("neighbor_attention_mask"),
                    "neighbor_pos_ids": batch.get("neighbor_pos_ids"),
                    "text_locations": batch.get("text_locations"),
                    "neighbor_images": batch.get("neighbor_images"),
                    "neighbor_images_pos_ids": batch.get("neighbor_images_pos_ids"),
                    "image_locations": batch.get("image_locations"),
                    "lpe": batch.get("lpe"),
                    "graph": batch.get("graph"),
                }
                gen_kwargs = {k: v for k, v in gen_kwargs.items() if v is not None}

                gen_model = model.module if hasattr(model, 'module') else model
                if is_decoder_only:
                    gen_kwargs = {}
                generated_ids = gen_model.generate(
                    input_ids=enc_ids,
                    attention_mask=enc_mask,
                    max_new_tokens=self.args.task_config.max_output_length,
                    do_sample=False,
                    num_beams=1,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    **gen_kwargs
                )

                if is_decoder_only:
                    generated_ids = generated_ids[:, enc_ids.shape[1]:]

                if tokenizer.pad_token_id != tokenizer.eos_token_id:
                    generated_ids = torch.where(
                        generated_ids == tokenizer.pad_token_id,
                        torch.tensor(tokenizer.eos_token_id, device=generated_ids.device),
                        generated_ids
                    )

                tgt_tokens = batch['labels'].clone()
                tgt_tokens[tgt_tokens == -100] = tokenizer.pad_token_id
                generated_captions = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
                gt_captions = tokenizer.batch_decode(tgt_tokens, skip_special_tokens=True)

                for cap_i in range(len(generated_captions)):
                    gen_text = generated_captions[cap_i].strip()
                    gt_text = gt_captions[cap_i].strip()
                    if gen_text and gt_text:
                        all_generated_captions.append(gen_text)
                        all_gt_captions.append([gt_text])

            if len(all_generated_captions) == 0:
                return {"rougeL": 0.0, "bleu4": 0.0, "rouge1": 0.0}

            bleu4_score = float(bleu_scorers[3](all_generated_captions, all_gt_captions))
            rouge_scores = rouge_scorer(all_generated_captions, all_gt_captions)
            rougeL = float(rouge_scores['rougeL_fmeasure'])
            rouge1 = float(rouge_scores['rouge1_fmeasure'])

        print(f"  ROUGE-L: {rougeL:.4f}  ROUGE-1: {rouge1:.4f}  BLEU@4: {bleu4_score:.4f}")

        return {"rougeL": rougeL, "bleu4": bleu4_score, "rouge1": rouge1}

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

        if self.args.train_val_test == "default_split":
            return osp.join(self.data_dir, f"node_cls", "default_split")
        else:
            split_dir = f"split_{self.args.train_val_test}" 
            return osp.join(self.data_dir, f"node_cls", split_dir)
    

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
                    glb_train_id = [self.data.global_map[i.item()] for i in train_mask.nonzero()]
                    glb_val_id = [self.data.global_map[i.item()] for i in val_mask.nonzero()]
                    glb_test_id = [self.data.global_map[i.item()] for i in test_mask.nonzero()]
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
