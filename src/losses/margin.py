import torch
import torch.nn as nn

class QueryMaskMarginLoss(nn.Module):
    """查询掩码边界损失"""
    def __init__(self, margin=1.0, weight=0.1):
        super().__init__()
        self.margin = margin
        self.weight = weight
        
    def forward(self, mask_embeddings):
        """
        Args:
            mask_embeddings: [B, K, C] 掩码嵌入向量
        Returns:
            loss: 边界损失
        """
        # 计算两两余弦相似度
        norm_embeddings = torch.nn.functional.normalize(mask_embeddings, p=2, dim=-1)
        similarity = torch.bmm(norm_embeddings, norm_embeddings.transpose(1, 2))  # [B, K, K]
        
        # 排除对角线
        eye = torch.eye(similarity.size(1), device=similarity.device).unsqueeze(0)
        similarity = similarity * (1 - eye)
        
        # 找到最大相似度
        max_similarity, _ = similarity.max(dim=-1)
        
        # 计算边界损失
        loss = torch.clamp(max_similarity - self.margin, min=0).mean()
        return self.weight * loss