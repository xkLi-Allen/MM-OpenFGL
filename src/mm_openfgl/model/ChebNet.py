import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv


class ChebNet(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_layers, K, dropout):
        super(ChebNet, self).__init__()
        self.convs = nn.ModuleList()
        self.dropout = dropout

        # 输入层
        self.convs.append(ChebConv(in_dim, hidden_dim, K=K))
        # 隐藏层
        for _ in range(num_layers - 1):
            self.convs.append(ChebConv(hidden_dim, hidden_dim, K=K))
        
        # 模态头
        self.vision_head = nn.Linear(hidden_dim, hidden_dim)
        self.text_head = nn.Linear(hidden_dim, hidden_dim)

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        self.vision_head.reset_parameters()
        self.text_head.reset_parameters()

    def forward(self, x, edge_index, use_subgraph=False):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)  # ChebConv 的 forward 只需要 edge_index
            if i != len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        # === 模态级输出 ===
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)
        return x, x_vision, x_text