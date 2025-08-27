import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.fft

class GMMF(nn.Module):
    """高斯增强多模态融合模块"""
    def __init__(self, vis_dim=768, txt_dim=768, hidden_dim=256, num_heads=8):
        super().__init__()
        
        # 视觉特征投影
        self.vis_proj = nn.Sequential(
            nn.Conv2d(vis_dim, hidden_dim, 1),
            nn.GroupNorm(8, hidden_dim),
            nn.GELU()
        )
        
        # 文本特征投影
        self.txt_proj = nn.Sequential(
            nn.Linear(txt_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU()
        )
        
        # 交叉注意力机制
        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        
        # 傅里叶变换处理
        self.fft_conv = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1)
        
    def forward(self, visual_feats, text_feats):
        """
        Args:
            visual_feats: [B, H, W, C] 视觉特征
            text_feats: [B, L, C] 文本特征
        Returns:
            fused_feats: [B, H, W, C] 融合后的特征
        """
        # 视觉特征处理 [B, C, H, W]
        B, H, W, C = visual_feats.shape
        vis_proj = self.vis_proj(visual_feats.permute(0, 3, 1, 2))  # [B, hidden_dim, H, W]
        
        # 文本特征处理
        txt_proj = self.txt_proj(text_feats)  # [B, L, hidden_dim]
        
        # 交叉注意力
        vis_flat = vis_proj.flatten(2).permute(0, 2, 1)  # [B, H*W, hidden_dim]
        attn_output, _ = self.cross_attn(
            query=txt_proj, 
            key=vis_flat, 
            value=vis_flat
        )
        
        # 傅里叶变换处理
        attn_reshaped = attn_output.transpose(1, 2).view(B, -1, H, W)
        
        # 傅里叶变换
        fft_feat = torch.fft.rfft2(attn_reshaped)
        amp = torch.abs(fft_feat)
        phase = torch.angle(fft_feat)
        
        # 高斯增强 (简化实现)
        gaussian = self._create_gaussian_filter(amp.shape[-2:], device=amp.device)
        amp_enhanced = amp * gaussian.unsqueeze(0).unsqueeze(0)
        
        # 逆傅里叶变换
        fft_enhanced = amp_enhanced * torch.exp(1j * phase)
        enhanced = torch.fft.irfft2(fft_enhanced)
        
        # 残差连接
        output = attn_reshaped + enhanced
        return output.permute(0, 2, 3, 1)  # [B, H, W, C]
    
    def _create_gaussian_filter(self, shape, sigma=1.0, device='cpu'):
        """创建高斯滤波器"""
        m, n = [(ss - 1.) / 2. for ss in shape]
        y, x = torch.meshgrid(
            torch.linspace(-m, m, shape[0], device=device),
            torch.linspace(-n, n, shape[1], device=device),
            indexing='ij'
        )
        h = torch.exp(-(x * x + y * y) / (2. * sigma * sigma))
        h = h / h.sum()
        return h