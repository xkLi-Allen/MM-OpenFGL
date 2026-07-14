import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    def __init__(self, input_dim, hid_dim, output_dim, num_layers=2, dropout=0.5):
        super(MLP, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.output_dim = output_dim
        self.layers = nn.ModuleList()
        self.layers.append(nn.Linear(input_dim, hid_dim)) 
            
        for _ in range(num_layers - 1):
            self.layers.append(nn.Linear(hid_dim, hid_dim))

        self.classifier = nn.Linear(hid_dim, output_dim)
        self.vision_head = nn.Linear(hid_dim, hid_dim)
        self.text_head = nn.Linear(hid_dim, hid_dim)

    def forward(self, data):
        x = data.x
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        logits = self.classifier(x)
        x_vision = F.dropout(F.relu(self.vision_head(x)), p=self.dropout, training=self.training)
        x_text = F.dropout(F.relu(self.text_head(x)), p=self.dropout, training=self.training)
        
        return logits, x, x_vision, x_text

    def reset_parameters(self):
        for layer in self.layers:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()