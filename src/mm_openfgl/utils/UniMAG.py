import os
import pandas as pd
import torch
from torch_geometric.data.data import Data
from torch_geometric.data import Dataset
import torch_geometric as pyg
from dgl.data.utils import load_graphs
from PIL import Image
from tqdm import tqdm
from torch_geometric.utils import degree,subgraph
import json
from mm_openfgl.utils.embedding_manager import EmbeddingManager
from torch_geometric.utils import to_scipy_sparse_matrix
from mm_openfgl.model.pretrained_VL_model import QWenFeatureExtractor
import numpy as np
import torch.nn as nn

def get_sparse_diagonal(sparse_tensor):
    indices = sparse_tensor.indices()
    values = sparse_tensor.values()
    num_nodes = sparse_tensor.size(0)

    is_diag = indices[0] == indices[1]

    diag_indices = indices[0][is_diag]
    diag_values = values[is_diag]

    diagonal_vector = torch.zeros(num_nodes, device=sparse_tensor.device)

    diagonal_vector[diag_indices] = diag_values

    return diagonal_vector

class UniMultimodalGraph(Dataset):
    def __init__(self,rootdir,dataset_name,device,encoder_name,pe_dim=None):
        self.rootdir = rootdir
        self.datadir = os.path.join(rootdir,dataset_name)
        self.dataset_name = dataset_name

        # 对于RedditS这样的大图片数据集，需要分batch加载生成embedding
        if self.dataset_name in ["RedditS","RedditM","Movies","Toys","Grocery","PixelRec50K"]:
            self.emb_by_batch = True
        else:
            self.emb_by_batch = False

        self.device = device
        self.encoder_name = encoder_name  # "Qwen/Qwen2.5-VL-3B-Instruct"
        if pe_dim is not None:
            self.pe_dim = pe_dim
        super().__init__(self.datadir)
        # self.data = torch.load(self.processed_paths[0]).to(self.device)
        self.data = torch.load(self.processed_paths[0]).cpu()
        output_feat = torch.load(self.processed_paths[1]).cpu()
        self.data.x = output_feat
    
    def get_multimodal_embs_new(self, raw_text, raw_image, return_separate: bool = False, batch_size: int = 64):
        """
        分批处理大数据集生成 embedding，保持原接口
        """
        model_name = self.encoder_name.split('/')[-1]
        print(f"Initializing extractor {self.encoder_name} on device {self.device}", flush=True)
        if model_name == "Qwen2-VL-7B-Instruct":
            extractor = QWenFeatureExtractor(self.encoder_name, self.device)
        else:
            raise Exception("not support")
        print("Extractor initialized", flush=True)

        proj_layer = nn.Linear(3584, 768).to(self.device)
        num_items = len(raw_text)

        # ------------------ 文本 embedding ------------------
        text_output_features = torch.zeros((num_items, 768))
        print(f"Start generating text embeddings: {num_items} items", flush=True)

        for start_idx in tqdm(range(0, num_items, batch_size), desc="Batch text embeddings"):
            end_idx = min(start_idx + batch_size, num_items)
            batch_texts = raw_text[start_idx:end_idx]

            batch_feats = []
            for text in batch_texts:
                feat = extractor.extract_text_features(text)
                batch_feats.append(feat.squeeze(0))
            batch_feats = torch.stack(batch_feats)
            batch_feats = proj_layer(batch_feats.to(self.device)).cpu().detach()

            text_output_features[start_idx:end_idx] = batch_feats
            del batch_feats
            torch.cuda.empty_cache()

        # ------------------ 图像 embedding ------------------
        image_output_features = torch.zeros((num_items, 768))
        print(f"Start generating image embeddings: {num_items} items", flush=True)

        for start_idx in tqdm(range(0, num_items, batch_size), desc="Batch image embeddings"):
            end_idx = min(start_idx + batch_size, num_items)
            batch_images = raw_image[start_idx:end_idx]

            batch_feats = []
            for image in batch_images:
                feat = extractor.extract_image_features(image).squeeze(0)
                batch_feats.append(feat)
            batch_feats = torch.stack(batch_feats)
            batch_feats = proj_layer(batch_feats.to(self.device)).cpu().detach()

            image_output_features[start_idx:end_idx] = batch_feats
            del batch_feats
            torch.cuda.empty_cache()

        # ------------------ 保存 embedding ------------------
        text_dir = os.path.join(self.rootdir, self.dataset_name, "text_features")
        os.makedirs(text_dir, exist_ok=True)
        text_filename = f"{self.dataset_name}_text_{self.encoder_name.replace('/', '_')}_{text_output_features.shape[1]}d.npy"
        np.save(os.path.join(text_dir, text_filename), text_output_features.numpy())

        image_dir = os.path.join(self.rootdir, self.dataset_name, "image_features")
        os.makedirs(image_dir, exist_ok=True)
        image_filename = f"{self.dataset_name}_image_{self.encoder_name.replace('/', '_')}_{image_output_features.shape[1]}d.npy"
        np.save(os.path.join(image_dir, image_filename), image_output_features.numpy())

        # 返回结果
        if return_separate:
            return text_output_features, image_output_features

        return torch.stack([text_output_features, image_output_features], dim=1)


    def add_random_walk_pe(self,data: Data, pe_dim: int) -> Data:
        """
        compute ppr score。
        input:
            data (torch_geometric.data.Data)
            pe_dim (int): 
        return:
            torch_geometric.data.Data: 
        """
        print(f"generate random_walk_pe for {self.dataset_name}")
        num_nodes = data.x.size(0)
        edge_index = data.edge_index

        adj = to_scipy_sparse_matrix(edge_index, num_nodes=num_nodes)
        
        deg = degree(edge_index[0], num_nodes=num_nodes)
        deg_inv = 1.0 / deg
        deg_inv[deg == 0] = 0

        D_inv = torch.diag(deg_inv).to_sparse_coo()
        
        adj_torch = torch.from_numpy(adj.toarray()).to_sparse_coo()
        P = torch.sparse.mm(adj_torch, D_inv)

        pe_list = []
        
        P_k = P.clone() 
        
        for k in range(1, pe_dim + 1):
            pe_list.append(get_sparse_diagonal(P_k))
            if k < pe_dim:
                P_k = torch.sparse.mm(P_k, P)

        data.pe = torch.stack(pe_list, dim=0).t()
    
        return data
    
    @property
    def raw_file_names(self):
        return []
    
    @property
    def processed_file_names(self):
        # return ["geometric_data_processed.pt","node_2_asin.pt","ppr_subgraph.pt"]
        return ["geometric_data_processed.pt","feat.pt"]
    
    def download(self):
        '''
            在检测到原始文件不存在时，download方法用于下载原始文件，并对原始文件进行相应的处理
            主要包括以下几点：
            1.从huggingface上下载原始数据集（包括数据集、数据集原始文本、数据集原始图像）
            2.对图像压缩包解压缩
            3.……
            由于不同数据集的下载后处理方式，以及文件形式都不同，所以download方法暂时省略
        '''
        os.makedirs(self.raw_dir, exist_ok=True)
        print('download方法代码有待补充')

    def process(self):
        data = self.get_raw_graph()
        # get raw_text and raw_image
        total_nodes = data.x.size(0)
        batch_size = 3000
        if self.emb_by_batch == True:
            output_feat_list = []
            for i in range(0, total_nodes, batch_size):
                start_idx = i
                end_idx = min(i + batch_size, total_nodes)
                raw_text = self.get_raw_text(start_idx = start_idx , end_idx = end_idx)
                raw_image = self.get_raw_image(start_idx = start_idx , end_idx = end_idx)
                output_feat = self.get_multimodal_embs_new(raw_text,raw_image)
                output_feat_list.append(output_feat)

                del raw_text
                del raw_image
            output_feat = torch.cat(output_feat_list,dim=0)
        else:
            raw_text = self.get_raw_text()
            raw_image = self.get_raw_image()
            output_feat = self.get_multimodal_embs_new(raw_text,raw_image)

        torch.save(output_feat,self.processed_paths[1])

        data_with_pe = self.add_random_walk_pe(data,self.pe_dim)
        torch.save(data_with_pe,self.processed_paths[0])
