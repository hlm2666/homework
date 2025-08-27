import torch
import torch.nn as nn
from .backbone import VisualBackbone, TextBackbone
from .gmmf import GMMF
from .dqm import DQM
from .transformer import TransformerDecoder

class LQMFormer(nn.Module):
    """LQMFormer 主模型"""
    def __init__(self, config):
        super().__init__()
        # 编码器
        self.visual_encoder = VisualBackbone(config.get('swin_type', "microsoft/swin-base-patch4-window12-384"))
        self.text_encoder = TextBackbone(config.get('bert_type', "bert-base-uncased"))
        
        # 多模态融合
        self.gmmf = GMMF(
            vis_dim=config.get('vis_dim', 768),
            txt_dim=config.get('txt_dim', 768),
            hidden_dim=config.get('hidden_dim', 256),
            num_heads=config.get('num_heads', 8)
        )
        
        # 动态查询模块
        self.dqm = DQM(
            num_queries=config.get('num_queries', 100),
            embed_dim=config.get('embed_dim', 256),
            top_p=config.get('top_p', 0.2)
        )
        
        # Transformer 解码器
        self.decoder = TransformerDecoder(
            num_layers=config.get('num_layers', 3),
            d_model=config.get('d_model', 256),
            nhead=config.get('nhead', 8),
            dim_feedforward=config.get('dim_feedforward', 1024),
            dropout=config.get('dropout', 0.1)
        )
        
        # 掩码预测头
        self.mask_head = nn.Sequential(
            nn.Conv2d(256, 128, 3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1)
        )
        
    def forward(self, images, input_ids, attention_mask):
        # 提取视觉特征 [B, H, W, C]
        visual_features = self.visual_encoder(images)
        B, H, W, C = visual_features.shape
        
        # 提取文本特征 [B, L, C]
        text_features = self.text_encoder(input_ids, attention_mask)
        
        # 多模态融合
        fused_features = self.gmmf(visual_features, text_features)  # [B, H, W, C]
        
        # 动态查询生成
        queries, scores = self.dqm(text_features)  # [B, K, C]
        
        # 准备解码器输入
        memory = fused_features.flatten(1, 2)  # [B, H*W, C]
        
        # Transformer 解码
        decoded = self.decoder(queries, memory)  # [B, K, C]
        
        # 重塑为空间特征
        decoded = decoded.transpose(1, 2).view(B, -1, H, W)  # [B, C, H, W]
        
        # 生成掩码预测
        masks = self.mask_head(decoded)  # [B, 1, H, W]
        
        return masks.squeeze(1), scores  # [B, H, W], [B, K]