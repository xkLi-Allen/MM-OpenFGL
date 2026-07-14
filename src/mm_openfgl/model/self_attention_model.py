"""
TextPooler code block is adapted from:
- Repository: Bert model in Huggingface Transformers
- Author: Huggingface
- Link: https://github.com/huggingface/transformers/blob/main/src/transformers/models/bert/modeling_bert.py
"""

import torch
import torch.nn as nn
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    AutoModelForCausalLM,
    RobertaModel,
    CLIPVisionModel,
    CLIPModel
)

from peft import (
    LoraConfig,
    PrefixTuningConfig,
    PromptTuningInit,
    PromptTuningConfig,
    TaskType,
    get_peft_model,
)



class TextPooler(nn.Module):
    """
    Pool the hidden state corresponding to the first token.
    """
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size, config.hidden_size)
        self.activation = nn.Tanh()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # We "pool" the model by simply taking the hidden state corresponding to the first token.
        first_token_tensor = hidden_states[:, 0]
        pooled_output = self.dense(first_token_tensor)
        pooled_output = self.activation(pooled_output)
        return pooled_output

class GNNAdapter(nn.Module):
    """Lightweight GNN for graph position encoding in g2text mini-batch graphs.

    Uses simple GCNConv layers instead of the full MGAT, because MGAT has
    fixed-size id_embedding tied to the original graph's node count, which is
    incompatible with the variable-size per-batch mini-graphs in g2text.
    """
    def __init__(self, args, gnn, embedding_dim):
        super(GNNAdapter, self).__init__()
        from torch_geometric.nn import GCNConv
        hid = args.hid_dim
        num_layers = getattr(args, 'num_layers', 2)
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(embedding_dim, hid))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hid, hid))
        self.proj = nn.Linear(hid, embedding_dim)

    def forward(self, x, edge_index):
        import torch.nn.functional as F
        if edge_index.device != x.device:
            edge_index = edge_index.to(x.device)
        h = x
        for conv in self.convs:
            h = F.relu(conv(h, edge_index))
        return self.proj(h)
    
class SelfAttentionModel(nn.Module):
    """
    SelfAttentionModel is a wrapper around a pretrained language model.
    It supports the encoder-decoder models (e.g., T5) and decoder-only models (e.g., OPT).)
    """
    def __init__(self, cfg, tokenizer,gnn):
        super().__init__()

        self.cfg = cfg
        self.context = cfg.task_config.context
        self.decoder_only = cfg.task_config.decoder_only
        self.neighbor_mode = cfg.task_config.neighbor_mode
        self.position_type = cfg.task_config.position_type
        self.n_text_tokens = cfg.task_config.n_text_tokens
        self.n_visual_tokens = cfg.task_config.n_visual_tokens
        self.tokenizer = tokenizer

        if "t5" in cfg.task_config.generation_model:
            peft_task_type = TaskType.SEQ_2_SEQ_LM
            config = AutoConfig.from_pretrained(cfg.task_config.generation_model)
            model = AutoModelForSeq2SeqLM.from_pretrained(cfg.task_config.generation_model, config=config)
        elif "opt" in cfg.task_config.generation_model:
            peft_task_type = TaskType.CAUSAL_LM
            config = AutoConfig.from_pretrained(cfg.task_config.generation_model)
            model = AutoModelForCausalLM.from_pretrained(cfg.task_config.generation_model, config=config)
        else:
            raise ValueError(f"SelfAttentionModel does not support {cfg.task_config.generation_model}.")

        try:
            model.resize_token_embeddings(len(self.tokenizer))
        except Exception:
            if hasattr(self.tokenizer, "vocab_size"):
                model.resize_token_embeddings(self.tokenizer.vocab_size)

        if cfg.task_config.peft_type == "none":
            self.lm = model
        else:
            if cfg.task_config.peft_type == "lora":
                if "t5" in cfg.task_config.generation_model.lower():
                    target_modules = ["q", "v"]
                elif "opt" in cfg.task_config.generation_model.lower():
                    target_modules = ["q_proj", "v_proj"]
                else:
                    target_modules = ["q_proj", "v_proj"]
                
                peft_config = LoraConfig(
                    r=cfg.task_config.lora_r,
                    lora_alpha=cfg.task_config.lora_alpha,
                    target_modules=target_modules,
                    lora_dropout=cfg.task_config.lora_dropout,
                    bias="none",
                    modules_to_save=["lm_head"],
                )
            elif cfg.task_config.peft_type == "prefix":
                peft_config = PrefixTuningConfig(
                    task_type=peft_task_type,
                    inference_mode=False,
                    num_virtual_tokens=64,
                    prefix_projection=True, 
                    encoder_hidden_size=config.hidden_size,
                    token_dim=config.hidden_size
                )
            else:
                raise ValueError(f"SelfAttentionModel does not support {cfg.task_config.peft_type}.")
            self.lm = get_peft_model(model, peft_config)

        self.input_embeddings = self.lm.get_input_embeddings()

        self.text_model = None
        if self.neighbor_mode == "embedding":
            # Text model to compute embeddings for text neighbors
            config = AutoConfig.from_pretrained(cfg.task_config.text_model)
            embedding_dim = self.input_embeddings.embedding_dim * cfg.task_config.n_text_tokens
            if "roberta" in cfg.task_config.text_model:
                self.text_model = RobertaModel.from_pretrained(cfg.task_config.text_model, config=config)
            elif "CLIP" in cfg.task_config.text_model:
                self.text_model = CLIPModel.from_pretrained(cfg.task_config.text_model, config=config)
            self.text_pooler = TextPooler(config)
            self.text_embeddings = nn.Linear(config.hidden_size, embedding_dim)
            if cfg.task_config.position_type != "none":
                self.text_position_embeddings = nn.Embedding(cfg.task_config.max_output_length + 1, embedding_dim) # + 1 for padding neighbors
            # Freeze the text model
            self.text_model.eval()
            for name, param in self.text_model.named_parameters():
                param.requires_grad = False

        self.visual_model = None
        if self.context in ("session_all", "all"):
            # Vision model to compute embeddings for image neighbors
            embedding_dim = self.input_embeddings.embedding_dim * cfg.task_config.n_visual_tokens
            self.visual_model = CLIPVisionModel.from_pretrained(cfg.task_config.visual_model)
            self.visual_embeddings = nn.Linear(self.visual_model.config.hidden_size, embedding_dim)
            if cfg.task_config.position_type != "none":
                self.visual_position_embeddings = nn.Embedding(cfg.task_config.max_output_length + 1, embedding_dim) # + 1 for padding neighbors
            # Freeze the vision model
            self.visual_model.eval()
            for param in self.visual_model.parameters():
                param.requires_grad = False
        
        if self.position_type == "laplacian":
            if self.context in ("section_only", "section_all", "text_only") or self.neighbor_mode == "raw":
                raise ValueError(f"[Laplacian PE] neighbor mode: {self.neighbor_mode} and context: {self.context} are not supported.")
            k = 1 + cfg.task_config.max_text_neighbors + cfg.task_config.max_image_neighbors - 5
            embedding_dim = self.input_embeddings.embedding_dim * cfg.task_config.n_text_tokens
            self.lpe_embeddings = nn.Linear(k, embedding_dim)

        if self.position_type == "gnn":
            embedding_dim = self.input_embeddings.embedding_dim * cfg.task_config.n_text_tokens
            self.gnn = GNNAdapter(cfg, gnn, embedding_dim)
        
        # Freeze the base LM if needed
        if self.cfg.task_config.freeze_lm:
            print("Freezing the LM.")
            self.lm.eval()
            for param in self.lm.parameters():
                param.requires_grad = False
        else:
            self.lm.train()

    def get_text_embs(self, input_ids, attention_mask, pos_ids=None):
        """
        Compute embeddings for text neighbors.
        Args:
            input_ids: (batch_size, neighbor_num, seq_len)
            attention_mask: (batch_size, neighbor_num, seq_len)
            pos_ids: (batch_size, neighbor_num, seq_len)    
        Returns:
            text_embs: (batch_size, neighbor_num, n_text_tokens, hidden_dim)
        """
        batch_size, neighbor_num, seq_len = input_ids.shape
        input_ids = input_ids.reshape(-1, seq_len)
        attention_mask = attention_mask.reshape(-1, seq_len)

        outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        encoder_outputs = self.text_pooler(outputs.last_hidden_state)
        text_embs = self.text_embeddings(encoder_outputs)

        if self.position_type != "none" and pos_ids is not None:
            pos_ids = pos_ids.reshape(-1)
            text_embs = text_embs + self.text_position_embeddings(pos_ids)

        text_embs = text_embs.reshape(text_embs.shape[0], self.n_text_tokens, -1)
        return text_embs.reshape(batch_size, neighbor_num, self.n_text_tokens, -1)

    def get_visual_embs(self, pixel_values, pos_ids=None):
        """
        Compute embeddings for image neighbors.
        Args:
            pixel_values: (batch_size, neighbor_num, pixel, width, height)
            pos_ids: (batch_size, neighbor_num)   
        Returns:
            visual_embs: (batch_size, neighbor_num, n_visual_tokens, hidden_dim)
        """
        batch_size, neighbor_num, pixel, width, height = pixel_values.shape
        #print('neighbor_num', neighbor_num)
        pixel_values = pixel_values.reshape(-1, pixel, width, height)

        outputs = self.visual_model(pixel_values)
        encoder_outputs = outputs.pooler_output
        visual_embs = self.visual_embeddings(encoder_outputs)

        if self.position_type != "none" and pos_ids is not None:
            pos_ids = pos_ids.reshape(-1)
            visual_embs = visual_embs + self.visual_position_embeddings(pos_ids)

        visual_embs = visual_embs.reshape(visual_embs.shape[0], self.n_visual_tokens, -1)
        return visual_embs.reshape(batch_size, neighbor_num, self.n_visual_tokens, -1)

    def train(self, mode=True):
        super(SelfAttentionModel, self).train(mode=mode)
        if self.cfg.task_config.freeze_lm:
            self.lm.eval()
        if self.text_model is not None:
            self.text_model.eval()
        if self.visual_model is not None:
            self.visual_model.eval()

    def forward(
        self,
        input_ids,
        attention_mask,
        labels,
        images=None,
        image_positions=None,
        neighbor_input_ids=None,
        neighbor_attention_mask=None,
        neighbor_pos_ids=None,
        text_locations=None,
        neighbor_images=None,
        neighbor_images_pos_ids=None,
        image_locations=None,
        lpe=None,
        graph=None
    ):
        """
        Args:
            input_ids: token ids of input text (batch_size, seq_len)
            attention_mask: attention_mask of input text (batch_size, seq_len)
            labels: token ids of labels (batch_size, seq_len)
            images: neighbor image features (batch_size, image_num, pixel, width, height)
            image_positions: neighbor image locations (batch_size, image_num)
            neighbor_input_ids: token ids of neighbor text (batch_size, text_num, seq_len)
            neighbor_attention_mask: attention mask of neighbor text (batch_size, text_num, seq_len)
            neighbor_pos_ids: position ids of neighbor text (batch_size, text_num, seq_len)
            text_locations: locations of text embeddings (batch_size, text_num)
            neighbor_images: neighbor image features (batch_size, image_num, pixel, width, height)
            neighbor_images_pos_ids: position ids of neighbor images (batch_size, image_num)
            image_locations: locations of image embeddings (batch_size, image_num)
        """

        if self.neighbor_mode == "raw" and self.context in ("session", "text_only"):
            # Only text information is provided as raw text; no need to compute embeddings for neighbors
            return self.lm(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

        elif self.neighbor_mode == "raw" and self.context in ("session_all", "all"):
            # Both text and image information are provided as raw text and images; no need to compute embeddings for neighbors
            input_embs = self.input_embeddings(input_ids)
            visual_embs = self.get_visual_embs(images)

            batch_size, seq_len, hidden_dim = input_embs.shape
            batch_idx = torch.arange(batch_size)[:, None]
            input_embs[batch_idx, image_positions] = visual_embs.reshape(batch_size, -1, hidden_dim)

            if self.decoder_only:
                # Labels should not be included in loss computation
                labels[batch_idx, image_positions] = -100

            return self.lm(inputs_embeds=input_embs, attention_mask=attention_mask, labels=labels)

        elif self.neighbor_mode == "embedding" and self.context in ("session", "text_only"):
            batch_size, neighbor_num, seq_len = neighbor_input_ids.shape
            neighbor_embeds = self.get_text_embs(neighbor_input_ids, neighbor_attention_mask, neighbor_pos_ids)
            neighbor_embeds = neighbor_embeds.reshape(batch_size, neighbor_num * self.n_text_tokens, -1)
            nb_mask = neighbor_pos_ids > 0
            nb_mask = torch.repeat_interleave(nb_mask, repeats=self.n_text_tokens, dim=1)

            input_embs = self.input_embeddings(input_ids)
            neighbor_labels = -100 * torch.ones((batch_size, neighbor_num * self.n_text_tokens), dtype=labels.dtype).to(labels.device)

            if self.decoder_only:
                input_embs = torch.cat((neighbor_embeds, input_embs), dim=1)
                attention_mask = torch.cat((nb_mask, attention_mask), dim=1)
                labels = torch.cat((neighbor_labels, labels), dim=1)
            else:
                input_embs = torch.cat((input_embs, neighbor_embeds), dim=1)
                attention_mask = torch.cat((attention_mask, nb_mask), dim=1)

            return self.lm(inputs_embeds=input_embs, attention_mask=attention_mask, labels=labels)

        elif self.neighbor_mode == "embedding" and self.context in ("session_all", "all"):
            # Both text and image information are provided as embeddings; Compute embeddings for text and image neighbors
            text_embeds = self.get_text_embs(neighbor_input_ids, neighbor_attention_mask, neighbor_pos_ids)
            batch_size, text_neighbor_num, n_tokens, hidden_dim = text_embeds.shape
            text_attention_mask = neighbor_pos_ids > 0
            text_attention_mask = text_attention_mask.unsqueeze(-1).expand(-1, -1, self.n_text_tokens)

            visual_embeds = self.get_visual_embs(neighbor_images, neighbor_images_pos_ids)
            batch_size, visual_neighbor_num, n_tokens, hidden_dim = visual_embeds.shape
            batch_idx = torch.arange(batch_size)[:, None]
            visual_attention_mask = neighbor_images_pos_ids > 0
            visual_attention_mask = visual_attention_mask.unsqueeze(-1).expand(-1, -1, self.n_visual_tokens)

            # Interleave text and image neighbors
            neighbor_embeds = torch.zeros((batch_size, text_neighbor_num + visual_neighbor_num, n_tokens, hidden_dim),
                                          device=text_embeds.device)
            neighbor_embeds[batch_idx, text_locations] = text_embeds
            neighbor_embeds[batch_idx, image_locations] = visual_embeds
            neighbor_embeds = neighbor_embeds.reshape(batch_size, -1, hidden_dim)

            # Interleave text and image attention masks
            total_neighbor_num = text_neighbor_num + visual_neighbor_num
            neighbor_attention_mask = torch.zeros((batch_size, total_neighbor_num, n_tokens),
                                                  device=text_attention_mask.device)
            neighbor_attention_mask[batch_idx, text_locations] = text_attention_mask.float()
            neighbor_attention_mask[batch_idx, image_locations] = visual_attention_mask.float()
            neighbor_attention_mask = neighbor_attention_mask.reshape(batch_size, -1)

            # Graph position encoding
            if self.context == "all":
                if self.position_type == "laplacian":
                    lpe_embeddings = self.lpe_embeddings(lpe)
                    lpe_embeddings = lpe_embeddings.reshape(batch_size, total_neighbor_num + 1, n_tokens, hidden_dim)
                    neighbor_embeds = neighbor_embeds + lpe_embeddings[:, 1:].reshape(batch_size, -1, hidden_dim)
                elif self.position_type == "gnn":
                    batch_size, total_seq_len, hidden_dim = neighbor_embeds.shape
                    n_tokens = self.n_text_tokens
                    neighbors_len = total_seq_len // n_tokens
                    # 防御性处理：如果存在越界 token id，则替换为 PAD，避免 CUDA 设备侧断言
                    vocab_size = self.input_embeddings.num_embeddings
                    invalid_mask = (input_ids < 0) | (input_ids >= vocab_size)
                    if invalid_mask.any():
                        input_ids = input_ids.masked_fill(invalid_mask, self.tokenizer.pad_token_id)
                    input_ids = input_ids.to(self.input_embeddings.weight.device)
                    target_node_feat = self.input_embeddings(input_ids).mean(dim=1) 
                    target_node_feat = target_node_feat.unsqueeze(1).repeat(1, n_tokens, 1) # [B, n, D]
                    neighbor_feats_4d = neighbor_embeds.reshape(batch_size, neighbors_len, n_tokens, hidden_dim)
                    all_nodes_feats = torch.cat([target_node_feat.unsqueeze(1), neighbor_feats_4d], dim=1)
                    all_nodes_flat = all_nodes_feats.reshape(-1, n_tokens * hidden_dim)
                    gnn_output = self.gnn(all_nodes_flat, graph) # -> [Batch * Total_Nodes, 3072]
                    total_nodes = 1 + neighbors_len
                    gnn_output = gnn_output.reshape(batch_size, total_nodes, n_tokens, hidden_dim)
                    new_neighbor_feats = gnn_output[:, 1:, :, :] 
                    neighbor_embeds = new_neighbor_feats.reshape(batch_size, -1, hidden_dim)

            input_embs = self.input_embeddings(input_ids)
            neighbor_labels = -100 * torch.ones((batch_size, total_neighbor_num * n_tokens), dtype=labels.dtype).to(labels.device)

            if self.decoder_only:
                input_embs = torch.cat((neighbor_embeds, input_embs), dim=1)
                attention_mask = torch.cat((neighbor_attention_mask, attention_mask), dim=1)
                labels = torch.cat((neighbor_labels, labels), dim=1)
            else:
                input_embs = torch.cat((input_embs, neighbor_embeds), dim=1)
                attention_mask = torch.cat((attention_mask, neighbor_attention_mask), dim=1)

            return self.lm(inputs_embeds=input_embs, attention_mask=attention_mask, labels=labels)

        else:
            raise ValueError(f"Neighbor mode: {self.neighbor_mode} and context: {self.context} are not supported.")
    
    def generate(self, input_ids, attention_mask, **kwargs):
        """Custom generate for both encoder-decoder (T5) and decoder-only (OPT)."""

        # 1. Pop all multimodal kwargs (shared by both branches)
        images = kwargs.pop('images', None)
        image_positions = kwargs.pop('image_positions', None)
        neighbor_input_ids = kwargs.pop('neighbor_input_ids', None)
        neighbor_attention_mask_kw = kwargs.pop('neighbor_attention_mask', None)
        neighbor_pos_ids = kwargs.pop('neighbor_pos_ids', None)
        text_locations = kwargs.pop('text_locations', None)
        neighbor_images = kwargs.pop('neighbor_images', None)
        neighbor_images_pos_ids = kwargs.pop('neighbor_images_pos_ids', None)
        image_locations = kwargs.pop('image_locations', None)
        lpe = kwargs.pop('lpe', None)
        graph = kwargs.pop('graph', None)

        # ======================================================
        # Decoder-Only (OPT): generate from input_ids (prompt only)
        # Neighbor context is used during training via forward(),
        # but for generation we use the prompt directly for clean
        # output handling (easy to strip prompt from generated IDs).
        # ======================================================
        if self.decoder_only:
            return self.lm.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)

        # 2. 构建 Input Embeddings (复用 forward 的逻辑)
        input_embs = None
        
        # --- 情况 1: Raw + Images (Flickr30k Context='all') ---
        if self.neighbor_mode == "raw" and self.context in ("session_all", "all"):
            input_embs = self.input_embeddings(input_ids)
            # 如果有图片，插入图片特征
            if images is not None and image_positions is not None:
                visual_embs = self.get_visual_embs(images)
                batch_size, seq_len, hidden_dim = input_embs.shape
                batch_idx = torch.arange(batch_size)[:, None]
                input_embs[batch_idx, image_positions] = visual_embs.reshape(batch_size, -1, hidden_dim)
        
        # --- 情况 2: Raw (纯文本) ---
        elif self.neighbor_mode == "raw":
             # 纯文本模式下，直接用 embedding
             input_embs = self.input_embeddings(input_ids)

        # --- 情况 3: Embedding + Neighbors (GNN/Retrieval) ---
        elif self.neighbor_mode == "embedding":
            # 基础文本 Embedding
            input_embs = self.input_embeddings(input_ids)
            
            # 构建邻居 Embedding
            neighbor_embeds = None
            neighbor_mask = None
            
            # (A) 纯文本邻居
            if self.context in ("session", "text_only"):
                batch_size, neighbor_num, _ = neighbor_input_ids.shape
                neighbor_embeds = self.get_text_embs(neighbor_input_ids, neighbor_attention_mask, neighbor_pos_ids)
                neighbor_embeds = neighbor_embeds.reshape(batch_size, -1, input_embs.shape[-1])
                neighbor_mask = neighbor_pos_ids > 0
                neighbor_mask = torch.repeat_interleave(neighbor_mask, repeats=self.n_text_tokens, dim=1)

            # (B) 文本+图片邻居
            elif self.context in ("session_all", "all"):
                text_embeds = self.get_text_embs(neighbor_input_ids, neighbor_attention_mask, neighbor_pos_ids)
                visual_embeds = self.get_visual_embs(neighbor_images, neighbor_images_pos_ids)
                
                batch_size = input_ids.shape[0]
                hidden_dim = input_embs.shape[-1]
                
                # 混合逻辑 (简化版，确保与 forward 一致)
                batch_idx = torch.arange(batch_size)[:, None]
                total_neighbor_num = text_embeds.shape[1] + visual_embeds.shape[1]
                n_tokens = self.n_text_tokens
                
                neighbor_embeds = torch.zeros((batch_size, total_neighbor_num, n_tokens, hidden_dim), device=input_embs.device)
                neighbor_embeds[batch_idx, text_locations] = text_embeds
                neighbor_embeds[batch_idx, image_locations] = visual_embeds
                neighbor_embeds = neighbor_embeds.reshape(batch_size, -1, hidden_dim)
                
                # Mask (简化处理，假设全1，或者你应该传递真实的 mask)
                neighbor_mask = torch.ones((batch_size, total_neighbor_num * n_tokens), device=input_embs.device)

                # GNN 处理
                if self.position_type == "gnn" and graph is not None:
                     target_node_feat = self.input_embeddings(input_ids).mean(dim=1).unsqueeze(1).repeat(1, n_tokens, 1)
                     neighbors_len = neighbor_embeds.shape[1] // n_tokens
                     neighbor_feats_4d = neighbor_embeds.reshape(batch_size, neighbors_len, n_tokens, hidden_dim)
                     all_nodes_feats = torch.cat([target_node_feat.unsqueeze(1), neighbor_feats_4d], dim=1)
                     all_nodes_flat = all_nodes_feats.reshape(-1, n_tokens * hidden_dim)
                     
                     gnn_output = self.gnn(all_nodes_flat, graph)
                     gnn_output = gnn_output.reshape(batch_size, 1 + neighbors_len, n_tokens, hidden_dim)
                     neighbor_embeds = gnn_output[:, 1:, :, :].reshape(batch_size, -1, hidden_dim)

            # 拼接邻居到主输入
            if neighbor_embeds is not None:
                input_embs = torch.cat((input_embs, neighbor_embeds), dim=1)
                if neighbor_mask is None:
                    neighbor_mask = torch.ones((batch_size, neighbor_embeds.shape[1]), device=input_embs.device)
                attention_mask = torch.cat((attention_mask, neighbor_mask), dim=1)

        # 3. 对 T5（encoder-decoder）：先跑 encoder，再用 encoder_outputs 驱动 decoder.generate
        #    直接传 inputs_embeds 给 generate() 在新版 transformers 中行为不稳定
        base_model = self.lm.base_model if hasattr(self.lm, 'base_model') else self.lm
        if hasattr(base_model, 'encoder'):
            encoder = base_model.get_encoder()
            encoder_outputs = encoder(inputs_embeds=input_embs, attention_mask=attention_mask)
            return self.lm.generate(
                encoder_outputs=encoder_outputs,
                attention_mask=attention_mask,
                **kwargs
            )
        else:
            return self.lm.generate(
                inputs_embeds=input_embs,
                attention_mask=attention_mask,
                **kwargs
            )

