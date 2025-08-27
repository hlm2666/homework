import torch
import torch.nn as nn
import torch.nn.functional as F

class SegmentationLoss(nn.Module):
    """分割损失 (BCEWithLogitsLoss + Dice Loss)"""
    def __init__(self, weight=1.0, dice_weight=0.5):
        super().__init__()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.weight = weight
        self.dice_weight = dice_weight
        
    def forward(self, pred, target):
        bce_loss = self.bce_loss(pred, target)
        
        # Dice Loss
        pred_sigmoid = torch.sigmoid(pred)
        intersection = (pred_sigmoid * target).sum()
        union = pred_sigmoid.sum() + target.sum()
        dice_loss = 1 - (2 * intersection + 1e-6) / (union + 1e-6)
        
        return self.weight * (bce_loss + self.dice_weight * dice_loss)