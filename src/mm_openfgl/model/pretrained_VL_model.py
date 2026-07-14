import argparse
import os
import pandas as pd
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, MllamaForConditionalGeneration, Qwen2VLForConditionalGeneration, \
    PaliGemmaForConditionalGeneration
from tqdm import tqdm

class QWenFeatureExtractor:
    def __init__(self, model_name, device):
        self.device = device
        local_model_path = "path/to/your/models/Qwen2-VL-7B-Instruct"

        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            local_model_path,
            torch_dtype=torch.bfloat16,
            device_map=device,  # "auto"
        )
        max_pixels = 1280 * 28 * 28
        self.processor = AutoProcessor.from_pretrained(local_model_path, max_pixels=max_pixels)

    def extract_features(self, image, text):
        messages = [
            {"role": "user", "content": [
                {"type": "image", "source": image},
                {"type": "text", "text": text}
            ]}
        ]
        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=False)
        inputs = self.processor(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        last_hidden_state = outputs.hidden_states[-1]

        TV_features = last_hidden_state.mean(dim=1)
        TV_features = TV_features.float()

        return TV_features.cpu().numpy()

    def extract_image_features(self, image):

        messages = [
            {"role": "user", "content": [
                {"type": "image", "source": image}
            ]}
        ]
        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=False)
        inputs = self.processor(
            image,
            input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

            # # 打印最后一层隐藏状态的形状
            # print(f"Extracted image features shape: {outputs.hidden_states[-1].shape}")
 
        # 获取最后一层隐藏状态
        last_hidden_state = outputs.hidden_states[-1]

        # 计算图像特征
        image_features = last_hidden_state.mean(dim=1)
        image_features = image_features.float()

        # return image_features.cpu().numpy()
        return image_features.cpu()
    
    def extract_text_features(self, text):
        """
        仅提取输入文本的特征。
        """
        messages = [
            {"role": "user", "content": [
                {"type": "text", "text": text}
            ]}
        ]

        input_text = self.processor.apply_chat_template(messages, add_generation_prompt=False)

        inputs = self.processor(
            text=input_text,
            add_special_tokens=False,
            return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs, output_hidden_states=True)

        # 获取最后一层 Transformer 的隐藏状态
        #    形状为 (batch_size, sequence_length, hidden_size)
        last_hidden_state = outputs.hidden_states[-1]

        # 6. 对序列长度维度进行平均池化，得到一个代表整个文本的固定大小的特征向量
        #    形状从 (1, sequence_length, hidden_size) 变为 (1, hidden_size)
        text_features = last_hidden_state.mean(dim=1)
        text_features = text_features.float()

        # 7. 将特征向量移动到CPU并转换为Numpy数组后返回
        # return text_features.cpu().numpy()
        return text_features.cpu()