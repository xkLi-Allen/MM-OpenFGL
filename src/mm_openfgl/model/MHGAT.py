import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

class MHGAT(nn.Module):
    """
    [MHGAT 精确版] Multimodal Hierarchical Graph Attention Network
    针对明确的 v_dim 和 t_dim 进行优化。
    输入 x 是 [Vision (768) | Text (768)] 的拼接。
    """
    def __init__(self, v_feat_dim, t_feat_dim, hidden_dim, num_layers, out_dim, dropout, heads=4, num_nodes=0, device=None):
        super(MHGAT, self).__init__()
        self.dropout = dropout
        self.v_dim = v_feat_dim
        self.t_dim = t_feat_dim
        
        # Shared per-node identity embedding (bridges visual and text streams)
        if num_nodes > 0:
            _dev = device if device is not None else torch.device('cpu')
            self.id_embedding = nn.Parameter(
                nn.init.xavier_normal_(torch.empty(num_nodes, hidden_dim, device=_dev)))
        else:
            self.id_embedding = None

        self.vis_projector = nn.Linear(v_feat_dim, hidden_dim)
        self.txt_projector = nn.Linear(t_feat_dim, hidden_dim)
        
        # [Step 2] Node-level Attention (GAT Layers)
        self.vis_gats = nn.ModuleList()
        self.txt_gats = nn.ModuleList()
        
        for _ in range(num_layers):
            # concat=False 模拟 sum/mean 聚合，保持维度为 hidden_dim
            self.vis_gats.append(
                GATConv(hidden_dim, hidden_dim, heads=heads, concat=False, dropout=dropout)
            )
            self.txt_gats.append(
                GATConv(hidden_dim, hidden_dim, heads=heads, concat=False, dropout=dropout)
            )
            
        # [Step 3] Modal-level Attention (融合层)
        # 输入维度是 2 * hidden_dim
        self.modal_att = nn.Linear(hidden_dim * 2, 1)

        # [Step 4] 输出适配层
        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, out_dim)

    def named_parameters(self, prefix='', recurse=True):
        for name, param in super().named_parameters(prefix=prefix, recurse=recurse):
            if name != 'id_embedding':
                yield name, param

    def reset_parameters(self):
        self.vis_projector.reset_parameters()
        self.txt_projector.reset_parameters()
        self.modal_att.reset_parameters()
        self.vision_head.reset_parameters()
        self.text_head.reset_parameters()
        for c in self.vis_gats: c.reset_parameters()
        for c in self.txt_gats: c.reset_parameters()

    def forward(self, data):
        # 1. 精确切片与投影
        # x: [N, 1536] -> x_v: [N, 768], x_t: [N, 768]
        x,edge_index = data.x,data.edge_index
        x_v_raw = x[:, :self.v_dim]
        x_t_raw = x[:, self.v_dim:]
        
        h_v = F.relu(self.vis_projector(x_v_raw)) 
        h_t = F.relu(self.txt_projector(x_t_raw))

        n = x.size(0)
        node_emb = self.id_embedding[:n] if self.id_embedding is not None else None

        h_v = F.dropout(h_v, p=self.dropout, training=self.training)
        h_t = F.dropout(h_t, p=self.dropout, training=self.training)
        
        for i in range(len(self.vis_gats)):
            h_v_res = h_v 
            h_v = self.vis_gats[i](h_v, edge_index)
            h_v = F.elu(h_v) + h_v_res
            if node_emb is not None:
                h_v = h_v + node_emb
            h_v = F.dropout(h_v, p=self.dropout, training=self.training)
            
            h_t_res = h_t
            h_t = self.txt_gats[i](h_t, edge_index)
            h_t = F.elu(h_t) + h_t_res
            if node_emb is not None:
                h_t = h_t + node_emb
            h_t = F.dropout(h_t, p=self.dropout, training=self.training)

        # 3. 模态级融合
        concat_h = torch.cat([h_v, h_t], dim=1) # [N, 2*hidden]
        att_score = self.modal_att(concat_h)    # [N, 1]
        beta = torch.sigmoid(att_score)         # Visual 权重
        
        final_emb = beta * h_v + (1 - beta) * h_t

        x_vision = self.vision_head(h_v)
        x_text = self.text_head(h_t)
        logits = self.classifier(final_emb)
        return logits, final_emb, x_vision, x_text