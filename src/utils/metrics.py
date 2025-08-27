import numpy as np
import torch
from sklearn.metrics import precision_recall_curve, roc_auc_score, confusion_matrix

class SegmentationMetrics:
    """分割任务评估指标"""
    @staticmethod
    def calculate_iou(pred_mask, gt_mask, threshold=0.5):
        """计算交并比（IoU）"""
        pred_bin = (pred_mask > threshold).float()
        intersection = (pred_bin * gt_mask).sum()
        union = pred_bin.sum() + gt_mask.sum() - intersection
        return intersection / (union + 1e-6)  # 避免除零错误

    @staticmethod
    def calculate_precision_at_x(pred_mask, gt_mask, threshold=0.5, x=0.7):
        """计算Precision@X（如Pr@0.7）"""
        iou = SegmentationMetrics.calculate_iou(pred_mask, gt_mask, threshold)
        return (iou > x).float().mean()

    @staticmethod
    def calculate_ap(recall, precision):
        """计算平均精度（AP）"""
        # 添加首尾点 (0,1) 和 (1,0)
        mrec = np.concatenate(([0.0], recall, [1.0]))
        mpre = np.concatenate(([1.0], precision, [0.0]))
        
        # 平滑Precision曲线
        for i in range(mpre.size - 1, 0, -1):
            mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
        
        # 计算曲线下面积
        i = np.where(mrec[1:] != mrec[:-1])[0]
        return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

    @staticmethod
    def compute_pixel_level_metrics(pred_scores, gt_masks):
        """像素级指标计算（AUC, F1等）[6](@ref)"""
        fpr, tpr, _ = precision_recall_curve(gt_masks.flatten(), pred_scores.flatten())
        auc_score = roc_auc_score(gt_masks.flatten(), pred_scores.flatten())
        precision, recall, _ = precision_recall_curve(gt_masks.flatten(), pred_scores.flatten())
        f1 = 2 * (precision * recall) / (precision + recall + 1e-16)
        max_f1 = np.max(f1)
        return auc_score, max_f1