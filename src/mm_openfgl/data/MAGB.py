import os
import pickle
import random
from typing import Dict, List
from transformers import AutoFeatureExtractor
import numpy as np
import pandas as pd
import torch
try:
    import dgl
except (ImportError, FileNotFoundError, OSError):
    dgl = None
from PIL import Image
from transformers import AutoTokenizer
from torch_geometric.data import Data
from scipy import sparse

MAGB_DATASETS = ['Toys', 'Movies', 'Grocery', 'RedditS']
MM_GRAPH_DATASETS = ['ele-fashion', 'sports', 'cloth']


def get_feature_extractor_for_model(model_name: str):
    try:
        feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    except (ValueError, OSError):
        from transformers import AutoProcessor
        feature_extractor = AutoProcessor.from_pretrained(model_name)
        if hasattr(feature_extractor, "image_processor"):
            feature_extractor = feature_extractor.image_processor
    return feature_extractor

def get_pixel_values_for_model(feature_extractor, img: Image.Image):
    pixel_values = feature_extractor(img.convert('RGB'), return_tensors="pt").pixel_values[0, ...]  # (3, H, W)
    return pixel_values

def compute_LPE(data, k=8):
    """
    计算图拉普拉斯位置编码 (Laplacian Positional Encoding)
    """
    # 提取 edge_index 构造稀疏矩阵
    edge_index = data.edge_index.cpu().numpy()
    node_num = data.x.size(0)
    
    adj = sparse.csr_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(node_num, node_num))
    
    # 构造归一化拉普拉斯矩阵: L = I - D^-1/2 * A * D^-1/2
    deg = np.array(adj.sum(1)).flatten()
    deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
    d_mat_inv_sqrt = sparse.diags(deg_inv_sqrt)
    l_norm = sparse.eye(node_num) - d_mat_inv_sqrt @ adj @ d_mat_inv_sqrt
    
    # 特征值分解
    try:
        evals, evecs = sparse.linalg.eigsh(l_norm, k=k+1, which='SM', return_eigenvectors=True)
    except:
        return torch.zeros((node_num, k))
        
    # 排序并取前 k 个（排除第一个平凡特征向量）
    idx = evals.argsort()
    evecs = evecs[:, idx[1:k+1]]
    
    return torch.from_numpy(evecs).float()

def load_MAGB(dataset_name: str, data_root: str = '/root/autodl-tmp/MMAG', split_seed: int = 42):
    if not isinstance(dataset_name, str):
        raise ValueError('dataset_name must be a string')

    csv_path = os.path.join(data_root, dataset_name, f'{dataset_name}.csv')
    df = pd.read_csv(csv_path)

    text_col = next((col for col in ["description1", "description", "DESCRIPTION", "text", "TEXT"] if col in df.columns), None)
    if text_col is None:
        raise ValueError(f"No text column found for dataset {dataset_name}. Available columns: {list(df.columns)}")
    valid_mask = (
        df[text_col].notna()
        & (df[text_col].astype(str).str.strip() != "")
        & (df[text_col].astype(str).str.lower() != "nan")
    )
    
    # 获取所有“有效数据”的索引 (Global Indices)
    valid_indices = df[valid_mask].index.to_numpy()
    
    dropped = len(df) - len(valid_indices)
    if dropped > 0:
        print(f"[MAGB] {len(valid_indices)}/{len(df)} valid nodes (dropped {dropped} empty).")


    rng = np.random.RandomState(split_seed)
    rng.shuffle(valid_indices)
    
    n = len(valid_indices)
    n_train = int(n * 0.6)
    n_val = int(n * 0.2)
    
    train_idx = valid_indices[:n_train].tolist()
    val_idx = valid_indices[n_train:n_train + n_val].tolist()
    test_idx = valid_indices[n_train + n_val:].tolist()

    # 返回完整的 df (保持图结构) 和 过滤后的索引 (保证训练质量)
    return df, train_idx, val_idx, test_idx

def build_prompt(title, neighbor_texts=None, dataset_name=None):

    if dataset_name == 'Flickr30k':
        task_str = "Generate a detailed description for the image based on the context."
        input_key = "Context"       
        neighbor_key = "Related Caption" # 邻居是相关的 captions
    elif dataset_name in MM_GRAPH_DATASETS:
        # mm-graph: 任务是根据邻居和图片预测标题
        task_str = "Generate the product title based on the image and related products."
        input_key = "Product Context" # 这里 Input 其实主要靠 Neighbor，Target Input 为空
        neighbor_key = "Related Product"
    else:
        # MAGB：Input是中心节点标题，目标是生成商品描述文案
        task_str = "Generate a natural-language description of the product node."
        input_key = "Title"
        neighbor_key = "Related Product"

    prompt = (
        f"### Task\n"
        f"{task_str}\n\n"
        f"### Input\n"
        f"{input_key}: {title}\n"
    )
    
    if neighbor_texts:
        prompt += "".join([f"- {neighbor_key} {i+1} Description: {t}\n"
                           for i, t in enumerate(neighbor_texts)])
    
    prompt += "\n### Output\nResult:"
    return prompt


class MAGB(torch.utils.data.Dataset):
    _graph_cache = {}
    _neighbor_cache = {}
    _text_tokenizer_cache = {}
    _visual_fe_cache = {}

    @classmethod
    def _get_graph_and_neighbors(cls, graph_path):
        if graph_path not in cls._graph_cache:
            g, _ = dgl.load_graphs(graph_path)
            g = g[0]
            cls._graph_cache[graph_path] = g
            nd = {}
            for i in range(g.num_nodes()):
                nd[i] = g.successors(i).tolist()
            cls._neighbor_cache[graph_path] = nd
        return cls._graph_cache[graph_path], cls._neighbor_cache[graph_path]

    @classmethod
    def _get_text_tokenizer(cls, model_name):
        if model_name not in cls._text_tokenizer_cache:
            tok = AutoTokenizer.from_pretrained(model_name, use_fast=False)
            tok.deprecation_warnings["Asking-to-pad-a-fast-tokenizer"] = True
            cls._text_tokenizer_cache[model_name] = tok
        return cls._text_tokenizer_cache[model_name]

    @classmethod
    def _get_visual_fe(cls, model_name):
        if model_name not in cls._visual_fe_cache:
            cls._visual_fe_cache[model_name] = get_feature_extractor_for_model(model_name)
        return cls._visual_fe_cache[model_name]

    def __init__(self, cfg, df, id_list, tokenizer, text_tokenizer=None, visual_feature_extractor=None):
        self.dataset_name = cfg.dataset.name
        self.data_root = cfg.dataset.data_root
        self.path = os.path.join(self.data_root, self.dataset_name)
        self.image_path = os.path.join(self.path, f'{self.dataset_name}Images_extracted', f'{self.dataset_name}Images')
        graph_path = os.path.join(self.path, f'{self.dataset_name}Graph.pt')
        self.graph, self.neighbor_dict = self._get_graph_and_neighbors(graph_path)
        
        self.context = cfg.task_config.context

        self.decoder_only = cfg.task_config.decoder_only
        self.neighbor_mode = cfg.task_config.neighbor_mode
        
        self.max_text_neighbors = cfg.task_config.max_text_neighbors
        self.max_image_neighbors = cfg.task_config.max_image_neighbors
        self.position_type = cfg.task_config.position_type
        
        self.df = df

        self.id_list = id_list  # indices into the original full csv
        self.tokenizer = tokenizer

        self.max_input_length = cfg.task_config.max_input_length
        self.max_output_length = cfg.task_config.max_output_length
        self.text_model = cfg.task_config.text_model
        self.text_tokenizer = text_tokenizer if text_tokenizer is not None else self._get_text_tokenizer(cfg.task_config.text_model)
        self.visual_feature_extractor = visual_feature_extractor if visual_feature_extractor is not None else self._get_visual_fe(cfg.task_config.visual_model)

        self.n_text_tokens = cfg.task_config.n_text_tokens
        self.n_visual_tokens = cfg.task_config.n_visual_tokens

       
    def __len__(self):
        return len(self.id_list)
    
    def get_section_images(self, n_id: int):
        file_name = os.path.join(self.image_path, f"{n_id}.jpg")
        if os.path.exists(file_name):
            try:
                with Image.open(file_name) as img:
                    section_image = get_pixel_values_for_model(self.visual_feature_extractor, img)
            except Exception as e:
                print(f"Error encountered: {e}")
            return section_image
        return None

    def __getitem__(self, index):
        global_index = self.id_list[index]
        if self.neighbor_mode == "embedding":
            return self.get_embedding_item(global_index)

        d = self.df.iloc[global_index]

        title_col = "title" if "title" in self.df.columns else ("TITLE" if "TITLE" in self.df.columns else None)
        desc_col = "description" if "description" in self.df.columns else ("DESCRIPTION" if "DESCRIPTION" in self.df.columns else None)
        text_col = "text" if "text" in self.df.columns else ("TEXT" if "TEXT" in self.df.columns else None)
        
        images = []
        image_positions = []
        neighbor_texts = []
        
        if self.dataset_name == 'Flickr30k':
            parts = [str(d[f'description{i}']) for i in range(2, 6)]
            target_texts = " ".join([p for p in parts if p.lower() != 'nan'])
        elif self.dataset_name in MM_GRAPH_DATASETS:
            target_texts = ""
        else:
            if title_col is None:
                raise KeyError("title")
            target_texts = str(d[title_col])
        
        if self.context == 'text_only':
            neighbors = self.neighbor_dict.get(global_index, [])
            neighbors = neighbors[:self.max_text_neighbors]

            for n_id in neighbors:
                n_row = self.df.iloc[n_id]
                if self.dataset_name == 'Flickr30k':
                    # Flickr30k: 邻居使用 description1-5 全部信息
                    n_parts = [str(n_row[f'description{i}']) for i in range(1, 6)]
                    n_text = " ".join([p for p in n_parts if p.lower() != 'nan'])
                elif self.dataset_name in MM_GRAPH_DATASETS:
                    # mm-graph: 使用 text
                    n_text = str(n_row['text'])
                else:
                    # MAGB: 使用 description
                    if desc_col is None:
                        raise KeyError("description")
                    n_text = str(n_row[desc_col])
                neighbor_texts.append(n_text)

            # 使用统一 prompt
            inputs = build_prompt(
                title=target_texts,
                neighbor_texts=neighbor_texts
            )
            input_ids = self.tokenizer(inputs, max_length=self.max_input_length, padding="do_not_pad", truncation=True, return_tensors="pt").input_ids[0]
        
        elif self.context == 'all':
            # 当前节点图像
            inputs = build_prompt(
                title=target_texts,
                neighbor_texts=[]
            )
            # 当前节点图像
            current_image = self.get_section_images(global_index)
            if current_image is None:
                # No image in the section
                visual_ids = torch.LongTensor(self.n_visual_tokens * [self.tokenizer.pad_token_id])
                images.append(torch.zeros((3,  224, 224), dtype=torch.float32))
            else:
                visual_ids = torch.LongTensor(self.n_visual_tokens * [self.tokenizer.pad_token_id])
                images.append(torch.tensor(current_image, dtype=torch.float32))
            
            max_text_length = self.max_input_length - self.n_visual_tokens
            input_ids = self.tokenizer(inputs, max_length=max_text_length, padding="do_not_pad", truncation=True, return_tensors="pt").input_ids[0]
            # Image is concatenated at the end of the input text from the target section
            image_positions.append(input_ids.shape[0] + torch.arange(self.n_visual_tokens))
            input_ids = torch.cat([input_ids, visual_ids], dim=0)
            
            # 处理邻居信息
            neighbors = self.neighbor_dict.get(global_index, [])
            neighbors = neighbors[:self.max_text_neighbors]  # 限制邻居数量

            for n_id in neighbors:
                n_row = self.df.iloc[n_id]
                if self.dataset_name == 'Flickr30k':
                    n_parts = [str(n_row[f'description{i}']) for i in range(1, 6)]
                    neighbor_texts = " ".join([p for p in n_parts if p.lower() != 'nan'])
                elif self.dataset_name in MM_GRAPH_DATASETS:
                    neighbor_texts = str(n_row[text_col] if text_col is not None else "")
                else:
                    if desc_col is None:
                        raise KeyError("description")
                    neighbor_texts = str(n_row[desc_col])
                    
                neighbor_image = self.get_section_images(n_id)
                
                if neighbor_image is None:
                    visual_ids = torch.LongTensor(self.n_visual_tokens * [self.tokenizer.pad_token_id])
                    neighbor_image = torch.zeros((3, 224, 224), dtype=torch.float32)
                else:
                    visual_ids = torch.LongTensor(self.n_visual_tokens * [self.tokenizer.pad_token_id])
                    neighbor_image = torch.tensor(neighbor_image, dtype=torch.float32)
                
                max_text_length = self.max_input_length - input_ids.shape[0] - self.n_visual_tokens
                context_ids = self.tokenizer(neighbor_texts, max_length=max_text_length, padding="do_not_pad", truncation=False, return_tensors="pt").input_ids[0]
                if input_ids.shape[0] + context_ids.shape[0] + visual_ids.shape[0] > self.max_input_length:
                    break
                images.append(neighbor_image)
                # Image is concatenated at the end of the input text from the corresponding section
                image_positions.append(input_ids.shape[0] + context_ids.shape[0] + torch.arange(self.n_visual_tokens))
                input_ids = torch.cat([input_ids, context_ids, visual_ids], dim=0)
            
        # Prepare labels for both decoder-only and encoder-decoder branches
        if self.dataset_name == 'Flickr30k':
            labels_str = str(d['description1'])
            if labels_str.lower() == 'nan':
                labels_str = ""
        elif self.dataset_name in MM_GRAPH_DATASETS:
            labels_str = str(d[text_col] if text_col is not None else "")
        else:
            if desc_col is None:
                raise KeyError("description")
            labels_str = str(d[desc_col])

        if self.decoder_only:
            seq_len = input_ids.size(0)
            padding_len = self.max_input_length - seq_len
            
            if padding_len > 0:
                # 手动创建 PAD Tensor
                pads = torch.full((padding_len,), self.tokenizer.pad_token_id, dtype=torch.long)
                # 拼接：[PAD, PAD, ..., INPUT]
                padded_input_ids = torch.cat([pads, input_ids], dim=0)
                # Mask 也要对应：PAD处为0，内容处为1
                padded_attention_mask = torch.cat([torch.zeros(padding_len, dtype=torch.long), torch.ones(seq_len, dtype=torch.long)], dim=0)
            else:
                # 如果过长，截取最右边（保留最新的Prompt信息）
                padded_input_ids = input_ids[-self.max_input_length:]
                padded_attention_mask = torch.ones(self.max_input_length, dtype=torch.long)

            label_ids_list = self.tokenizer(
                labels_str, 
                add_special_tokens=False, 
                truncation=True, 
                max_length=self.max_output_length - 1
            ).input_ids
            
            # 手动追加 EOS Token
            label_ids_list.append(self.tokenizer.eos_token_id)
            label_tensor = torch.tensor(label_ids_list, dtype=torch.long)
            
            l_seq_len = label_tensor.size(0)
            l_pad_len = self.max_output_length - l_seq_len
            
            if l_pad_len > 0:
                l_pads = torch.full((l_pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)
                # 拼接：[LABEL, EOS, PAD, PAD...]
                padded_labels = torch.cat([label_tensor, l_pads], dim=0)
                
                # 计算 Loss 的 Label：PAD 部分设为 -100
                l_ignore = torch.full((l_pad_len,), -100, dtype=torch.long)
                padded_loss_labels = torch.cat([label_tensor, l_ignore], dim=0)
                
                # Label 的 Attention Mask：PAD 部分设为 0
                label_mask = torch.cat([torch.ones(l_seq_len, dtype=torch.long), torch.zeros(l_pad_len, dtype=torch.long)], dim=0)
            else:
                padded_labels = label_tensor[:self.max_output_length]
                padded_loss_labels = padded_labels
                label_mask = torch.ones(self.max_output_length, dtype=torch.long)

            # 最终 Input: [Left-Padded Prompt] + [Right-Padded Label]
            final_input_ids = torch.cat([padded_input_ids, padded_labels], dim=0) 
            # 最终 Mask: [0...0, 1...1] + [1...1, 0...0]
            final_attention_mask = torch.cat([padded_attention_mask, label_mask], dim=0)
            # 最终 Labels (用于Loss): Prompt部分为-100, Label部分正常(Pad为-100)
            prompt_ignore = torch.full((self.max_input_length,), -100, dtype=torch.long)
            final_labels = torch.cat([prompt_ignore, padded_loss_labels], dim=0)

            result = {
                "input_ids": final_input_ids,
                "attention_mask": final_attention_mask,
                "labels": final_labels
            }
            
        else:
            # For encoder-decoder models, labels are the summary of the target section
            model_inputs = self.tokenizer.pad({"input_ids": [input_ids]}, max_length=self.max_input_length, padding="max_length", return_tensors="pt")
            labels_ids = self.tokenizer(labels_str, max_length=self.max_output_length, padding="max_length", truncation=True, return_tensors="pt").input_ids[0]
            labels_with_ignore_index = torch.LongTensor([label if label != 0 else -100 for label in labels_ids])
            result = {"input_ids": model_inputs.input_ids[0], "attention_mask": model_inputs.attention_mask[0], "labels": labels_with_ignore_index}
            
        #lbl = result["labels"]
        #print(f"[DEBUG][sample {index}] labels min={lbl.min().item()}, max={lbl.max().item()}, shape={lbl.shape}, vocab_size={self.tokenizer.vocab_size}")
        
        if self.context == 'all':
            images = torch.stack(images, dim=0)
            image_positions = torch.cat(image_positions, dim=0)
            result["images"] = images
            result["image_positions"] = image_positions
            #print(f"[DEBUG] images shape: {result['images'].shape}")
            #print(f"[DEBUG] image_positions shape: {result['image_positions'].shape}")
        
        #print(f"[DEBUG] input_ids shape: {result['input_ids'].shape}")
        #print(f"[DEBUG] attention_mask shape: {result['attention_mask'].shape}")
        #print(f"[DEBUG] labels shape: {result['labels'].shape}")
    
        return result

    def get_embedding_item(self, global_index):
        d = self.df.iloc[global_index]
        
        if self.dataset_name == 'Flickr30k':
            # Input = desc2 + desc3 + desc4 + desc5
            parts = [str(d[f'description{i}']) for i in range(2, 6)]
            target_texts = " ".join([p for p in parts if p.lower() != 'nan'])
        elif self.dataset_name in MM_GRAPH_DATASETS:
            target_texts = "Product Item"   
        else:
            target_texts = str(d['title'])
        # 构造 Target Prompt
        inputs = build_prompt(title=target_texts, neighbor_texts=[]) # Embedding 模式下 Prompt 只包含自身
        target_input_ids = self.tokenizer(inputs, padding="do_not_pad", truncation=True, max_length=self.max_input_length, return_tensors="pt").input_ids[0]

        if self.decoder_only:
            # --- Input (Left Padding) ---
            seq_len = target_input_ids.size(0)
            padding_len = self.max_input_length - seq_len
            if padding_len > 0:
                pads = torch.full((padding_len,), self.tokenizer.pad_token_id, dtype=torch.long)
                padded_input_ids = torch.cat([pads, target_input_ids], dim=0)
                padded_attention_mask = torch.cat([torch.zeros(padding_len, dtype=torch.long), torch.ones(seq_len, dtype=torch.long)], dim=0)
            else:
                padded_input_ids = target_input_ids[-self.max_input_length:]
                padded_attention_mask = torch.ones(self.max_input_length, dtype=torch.long)

            # --- Label (Right Padding) ---
            if self.dataset_name == 'Flickr30k':
                labels_str = str(d['description1'])
                if labels_str.lower() == 'nan': labels_str = ""
            elif self.dataset_name in MM_GRAPH_DATASETS:
                labels_str = str(d['text'])
            else:
                labels_str = str(d['description'])
            label_tokens = self.tokenizer(labels_str, add_special_tokens=False, truncation=True, max_length=self.max_output_length-1).input_ids
            label_tokens.append(self.tokenizer.eos_token_id)
            label_tensor = torch.tensor(label_tokens, dtype=torch.long)
            
            l_seq_len = label_tensor.size(0)
            l_pad_len = self.max_output_length - l_seq_len
            if l_pad_len > 0:
                l_pads = torch.full((l_pad_len,), self.tokenizer.pad_token_id, dtype=torch.long)
                padded_labels = torch.cat([label_tensor, l_pads], dim=0)
                label_mask = torch.ones(self.max_output_length, dtype=torch.long) 
                # Label Ignore (用于 Loss)
                l_ignore = torch.full((l_pad_len,), -100, dtype=torch.long)
                padded_loss_labels = torch.cat([label_tensor, l_ignore], dim=0)
            else:
                padded_labels = label_tensor[:self.max_output_length]
                padded_loss_labels = padded_labels
                label_mask = torch.ones(self.max_output_length, dtype=torch.long)

            # --- Concat ---
            final_input_ids = torch.cat([padded_input_ids, padded_labels], dim=0)
            final_attention_mask = torch.cat([padded_attention_mask, label_mask], dim=0)
            prompt_ignore = torch.full((self.max_input_length,), -100, dtype=torch.long)
            final_labels = torch.cat([prompt_ignore, padded_loss_labels], dim=0)
            
        else:
            # Encoder-Decoder 逻辑 (T5/BART)
            # Input Right Padding
            model_inputs = self.tokenizer.pad({"input_ids": [target_input_ids]}, max_length=self.max_input_length, padding="max_length", return_tensors="pt")
            final_input_ids = model_inputs.input_ids[0]
            final_attention_mask = model_inputs.attention_mask[0]
            
            # Label processing
            # [修改点]：添加数据集判断逻辑，动态获取标签文本，而不是硬编码 'description'
            if self.dataset_name == 'Flickr30k':
                labels_str = str(d['description1'])
                if labels_str.lower() == 'nan': labels_str = ""
            elif self.dataset_name in MM_GRAPH_DATASETS:
                labels_str = str(d['text'])
            else:
                labels_str = str(d['description'])
            
            # Label processing
            #with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(labels_str, max_length=self.max_output_length, padding="max_length", truncation=True, return_tensors="pt").input_ids[0]
            final_labels = torch.LongTensor([label if label != self.tokenizer.pad_token_id else -100 for label in labels])


        # ==============================================================
        # 2. Neighbors Collection (Graph Construction)
        # ==============================================================
        
        neighbor_texts = []
        neighbor_images = []
        
        # 记录 Token 位置信息
        position_texts = []   # 这里的 position 指的是 Graph 里的相对位置/跳数，或者就是简单的顺序
        position_images = []
        
        # 记录 Flatten Sequence 中的索引 (用于 PEFT 插入 embedding)
        location_texts = []
        location_images = []
        
        location = 0  # 当前 Neighbor 序列的指针
        edge_list = [] # 用于 GNN/Laplacian

        # Graph Index: Target Node is always 0
        # 我们把 target 视为 graph 的中心
        
        # 获取真实邻居
        neighbors = self.neighbor_dict.get(global_index, [])
        if global_index not in neighbors:
            neighbors = [global_index] + neighbors
        else:
            neighbors.remove(global_index)
            neighbors = [global_index] + neighbors
        neighbors = neighbors[:self.max_text_neighbors] 

        for n_idx, n_id in enumerate(neighbors):
            n_row = self.df.iloc[n_id]
            is_self = (n_id == global_index)
            n_desc = ""
            
            if self.dataset_name == 'Flickr30k':
                if is_self:
                    n_parts = [str(n_row[f'description{i}']) for i in range(2, 6)]
                else:
                    n_parts = [str(n_row[f'description{i}']) for i in range(1, 6)]
                n_desc = " ".join([p for p in n_parts if p.lower() != 'nan'])             
            elif self.dataset_name in MM_GRAPH_DATASETS:
                if is_self:
                    n_desc = "" 
                else:
                    n_desc = str(n_row['text'])
            else:
                if is_self:
                    n_desc = str(n_row['title'])
                else:
                    n_desc = str(n_row['description'])

            if not n_desc or n_desc.lower() == 'nan': n_desc = ""

            neighbor_texts.append(n_desc)
            position_texts.append(n_idx + 1) # Position 1, 2, 3...
            location_texts.append(location)
            
            edge_list.append((0, location + 1)) 
            
            location += 1

            # --- Neighbor Image ---
            n_image = self.get_section_images(n_id)
            if n_image is not None:
                neighbor_images.append(n_image.clone().detach().to(torch.float32))
            else:
                neighbor_images.append(torch.zeros((3, 224, 224), dtype=torch.float32))
            
            position_images.append(n_idx + 1)
            location_images.append(location)
            
            # Graph Edge: Target(0) <-> Neighbor_Image(location + 1)
            edge_list.append((0, location + 1))
            # Graph Edge: Neighbor_Text <-> Neighbor_Image (同一个商品)
            edge_list.append((location - 1 + 1, location + 1))
            
            location += 1

        # ==============================================================
        # 3. Graph Positional Encoding (Laplacian / GNN)
        # ==============================================================
        # Node num = 1 (Target) + neighbors
        total_neighbor_nodes = len(neighbor_texts) + len(neighbor_images) # location 的总数
        node_num = 1 + total_neighbor_nodes
        
        # 如果没有邻居，edge_list 为空，需要处理
        if len(edge_list) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.LongTensor(edge_list).t().contiguous()

        lpe = None
        graph_data = None

        if self.position_type == 'laplacian':
            # 需要计算 Laplacian PE
            # node_value 只是占位符
            node_value = torch.zeros((node_num))
            g_data = Data(x=node_value, edge_index=edge_index)
            # 这里的 utils.compute_LPE 需要你能访问到
            try:
                lpe = compute_LPE(g_data, k=8) # k 值可能需要根据 args 调整
            except:
                lpe = torch.zeros((node_num, 8)) # Fallback

        elif self.position_type == 'gnn':
            # GNN 通常需要归一化的邻接矩阵
            graph_data = edge_index

        # Neighbor Padding (Pad lists to max length)
        
        while len(neighbor_texts) < self.max_text_neighbors:
            neighbor_texts.append("")
            position_texts.append(0) # Pad position is 0
            location_texts.append(location)
            location += 1
        
        # Pad Images
        while len(neighbor_images) < self.max_image_neighbors:
            neighbor_images.append(torch.zeros((3, 224, 224), dtype=torch.float32))
            position_images.append(0)
            location_images.append(location)
            location += 1
                   
        tokenizer_to_use = self.text_tokenizer if hasattr(self, 'text_tokenizer') else self.tokenizer
        neighbor_encodings = tokenizer_to_use(
            neighbor_texts, 
            max_length=self.n_text_tokens, # 这里很关键，通常只取特征，不用太长
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
        )
        
        # 组装结果
        result = {
            "input_ids": final_input_ids,
            "attention_mask": final_attention_mask,
            "labels": final_labels,
            
            "neighbor_input_ids": neighbor_encodings.input_ids,
            "neighbor_attention_mask": neighbor_encodings.attention_mask,
            "neighbor_pos_ids": torch.LongTensor(position_texts),
            "text_locations": torch.LongTensor(location_texts),
            
            "neighbor_images": torch.stack(neighbor_images, dim=0),
            "neighbor_images_pos_ids": torch.LongTensor(position_images),
            "image_locations": torch.LongTensor(location_images)
        }
        
        if self.position_type == 'laplacian' and lpe is not None:
            result["lpe"] = lpe
        if self.position_type == 'gnn' and graph_data is not None:
            result["graph"] = graph_data

        return result
    
def collate_fn(batch):
    input_ids = torch.stack([b['input_ids'] for b in batch])
    attention_mask = torch.stack([b['attention_mask'] for b in batch])
    labels = torch.stack([b['labels'] for b in batch])

    result = {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels,
    }

    # 获取第一个样本的 keys，用于判断模式
    elem = batch[0]

    if 'images' in elem:
        max_images = max([b['images'].shape[0] for b in batch])
        images_list = []
        image_positions_list = []

        for b in batch:
            current_img_num = b['images'].shape[0]
            n_pad = max_images - current_img_num
            
            if n_pad > 0:
                # Pad Images
                pad_imgs = torch.zeros((n_pad, 3, 224, 224), dtype=b['images'].dtype)
                images_list.append(torch.cat([b['images'], pad_imgs], dim=0))
                
                # Pad Image Positions
                if current_img_num > 0:
                    tokens_per_image = b['image_positions'].shape[0] // current_img_num
                else:
                    tokens_per_image = 0
                pad_positions = torch.zeros((n_pad * tokens_per_image,), dtype=b['image_positions'].dtype)
                image_positions_list.append(torch.cat([b['image_positions'], pad_positions], dim=0))
            else:
                images_list.append(b['images'])
                image_positions_list.append(b['image_positions'])

        result['images'] = torch.stack(images_list, dim=0)
        result['image_positions'] = torch.stack(image_positions_list, dim=0)

    elif 'neighbor_images' in elem:
        # 邻居文本相关
        result['neighbor_input_ids'] = torch.stack([b['neighbor_input_ids'] for b in batch])
        result['neighbor_attention_mask'] = torch.stack([b['neighbor_attention_mask'] for b in batch])
        result['neighbor_pos_ids'] = torch.stack([b['neighbor_pos_ids'] for b in batch])
        result['text_locations'] = torch.stack([b['text_locations'] for b in batch])
        
        # 邻居图片相关
        result['neighbor_images'] = torch.stack([b['neighbor_images'] for b in batch])
        result['neighbor_images_pos_ids'] = torch.stack([b['neighbor_images_pos_ids'] for b in batch])
        result['image_locations'] = torch.stack([b['image_locations'] for b in batch])
        
        # 可选: Graph 相关 (LPE / Edge Index)
        if 'lpe' in elem:
            result['lpe'] = torch.stack([b['lpe'] for b in batch])
        
        if 'graph' in elem:
            nodes_per_sample = 1 + result['neighbor_pos_ids'].shape[1] + result['neighbor_images_pos_ids'].shape[1]
            
            big_edge_index_list = []
            for i, b in enumerate(batch):
                edge_index = b['graph'] # [2, E]
                offset = i * nodes_per_sample
                shifted_edge_index = edge_index + offset
                
                big_edge_index_list.append(shifted_edge_index)
            
            result['graph'] = torch.cat(big_edge_index_list, dim=1)

    return result


