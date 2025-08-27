import torch
import torch.nn as nn
import torch.nn.functional as F

class DQM(nn.Module):
    """动态查询模块"""
    def __init__(self, num_queries=100, embed_dim=256, top_p=0.2):
        super().__init__()
        self.num_queries = num_queries
        self.top_p = top_p
        
        # 查询库
        self.query_bank = nn.Parameter(torch.randn(num_queries, embed_dim))
        
        # 评分网络
        self.scoring_network = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
            nn.Sigmoid()
        )
        
        # 查询投影
        self.query_proj = nn.Linear(embed_dim, embed_dim)
        self.key_proj = nn.Linear(embed_dim, embed_dim)
        self.value_proj = nn.Linear(embed_dim, embed_dim)
        
    def forward(self, text_features):
        """
        Args:
            text_features: [B, L, C] 文本特征
        Returns:
            selected_queries: [B, K, C] 选择的查询向量
        """
        B, L, C = text_features.shape
        
        # 查询-键-值投影
        Q = self.query_proj(self.query_bank).unsqueeze(0).expand(B, -1, -1)  # [B, N, C]
        K = self.key_proj(text_features)  # [B, L, C]
        V = self.value_proj(text_features)  # [B, L, C]
        
        # 注意力计算
        attn_scores = torch.matmul(Q, K.transpose(1, 2)) / (C ** 0.5)  # [B, N, L]
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # 加权求和
        queries = torch.matmul(attn_weights, V)  # [B, N, C]
        
        # 评分网络
        scores = self.scoring_network(queries).squeeze(-1)  # [B, N]
        
        # Top-p 选择
        k = max(1, int(self.num_queries * self.top_p))
        top_scores, top_indices = torch.topk(scores, k, dim=1)
        
        # 选择top-k查询
        selected_queries = torch.stack([
            queries[i, top_indices[i]] for i in range(B)
        ])
        
        return selected_queries, top_scores