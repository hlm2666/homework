import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

class ResultVisualizer:
    """训练结果可视化工具"""
    @staticmethod
    def plot_loss_curves(train_loss, val_loss, save_path=None):
        """绘制训练/验证损失曲线[4](@ref)"""
        plt.figure(figsize=(10, 6))
        epochs = range(1, len(train_loss) + 1)
        plt.plot(epochs, train_loss, 'b-', label='Training Loss')
        plt.plot(epochs, val_loss, 'r-', label='Validation Loss')
        plt.title('Training & Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        if save_path:
            plt.savefig(f"{save_path}/loss_curve.png")
            plt.close()
    
    @staticmethod
    def plot_pr_curve(precision, recall, ap, save_path=None):
        """绘制PR曲线[4](@ref)"""
        plt.figure(figsize=(10, 6))
        plt.plot(recall, precision, 'b-', label=f'PR Curve (AP={ap:.2f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend()
        plt.grid(True)
        if save_path:
            plt.savefig(f"{save_path}/pr_curve.png")
            plt.close()

    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names, save_path=None):
        """绘制混淆矩阵[4](@ref)"""
        cm = confusion_matrix(y_true, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
        plt.figure(figsize=(10, 8))
        disp.plot(cmap=plt.cm.Blues)
        plt.title('Confusion Matrix')
        if save_path:
            plt.savefig(f"{save_path}/confusion_matrix.png")
            plt.close()

    @staticmethod
    def visualize_masks(image, gt_mask, pred_mask, save_path=None):
        """可视化分割结果（三图对比）[7](@ref)"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        titles = ['Input Image', 'Ground Truth', 'Prediction']
        images = [image, gt_mask, pred_mask]
        
        for ax, title, img in zip(axes, titles, images):
            ax.imshow(img, cmap='gray' if 'mask' in title else None)
            ax.set_title(title)
            ax.axis('off')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(f"{save_path}/mask_comparison.png")
            plt.close()