
import torch
from transformers import AutoModel,AutoTokenizer


def mean_pooling(model_output, attention_mask):
    token_embeddings = model_output
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

text_ids = {
    'tiny': 'sentence-transformers/all-MiniLM-L6-v2',
    'sbert':  'sentence-transformers/multi-qa-distilbert-cos-v1',   
    'e5': 'intfloat/e5-base-v2',
    'deberta': 'microsoft/deberta-v3-base',
}

feat_dims = {
    'tiny': 384,
    'sbert': 768,
    'e5': 768,
    'deberta': 768,
}

class TextEncoder(torch.nn.Module):
    def __init__(self,args,text_model='tiny'):
        super().__init__()
        self.args = args
        self.text_feature_dim = feat_dims[text_model]
        self.text_model_type = text_model
        text_id = text_ids[text_model]
        self.text_encoder = AutoModel.from_pretrained(text_id)
        self.tokenizer = AutoTokenizer.from_pretrained(text_id)
        
    def encode_text(self,input_ids, attention_mask,**kwargs):
        # tokenized_inputs = self.tokenizer(input_ids)
        text_output = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_embs = mean_pooling(text_output.last_hidden_state, attention_mask)
        return text_embs
    
    def encode_text_embs(self, input_embs, attention_mask):
        text_output = self.text_encoder(inputs_embeds=input_embs, attention_mask=attention_mask)
        text_embs = mean_pooling(text_output.last_hidden_state, attention_mask)
        return text_embs
    
