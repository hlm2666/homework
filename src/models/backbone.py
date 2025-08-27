import torch
import torch.nn as nn
from transformers import SwinModel
from transformers import BertModel, BertTokenizer


class VisualBackbone(nn.Module):
    """Swin Transformer 视觉编码器"""
    def __init__(self, model_name="microsoft/swin-base-patch4-window12-384"):
        super().__init__()
        self.model = SwinModel.from_pretrained(model_name)
        
    def forward(self, x):
        outputs = self.model(x)
        return outputs.last_hidden_state  # [B, H, W, C]

class TextBackbone(nn.Module):
    """BERT 文本编码器"""
    def __init__(self, model_name="bert-base-uncased"):
        super().__init__()
        self.model = BertModel.from_pretrained(model_name)
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        
    def forward(self, input_ids, attention_mask):
        outputs = self.model(input_ids, attention_mask=attention_mask)
        return outputs.last_hidden_state  # [B, L, C]
    
    def tokenize(self, texts, max_length=50):
        """文本预处理"""
        return self.tokenizer(
            texts, 
            padding='max_length', 
            max_length=max_length, 
            truncation=True,
            return_tensors='pt'
        )