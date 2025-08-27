import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.cuda.amp import GradScaler, autocast
from src.models.lqmformer import LQMFormer  # 自定义模型
from src.data.dataset import RefCOCODataset  # 自定义数据集
from src.losses.segmentation import SegmentationLoss
from src.losses.margin import QueryMaskMarginLoss
from src.utils.metrics import calculate_iou
from src.config import paths  # 路径配置

def train_model(args):
    # 设备配置
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 数据集加载
    train_dataset = RefCOCODataset(
        root_dir=paths.DATASET_DIR, 
        split="train", 
        transform=get_train_transforms(args.image_size)
    )
    train_loader = DataLoader(
        train_dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=4
    )

    # 初始化模型
    model = LQMFormer(config=args.model_config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    
    # 损失函数
    seg_loss = SegmentationLoss(weight=1.0, dice_weight=0.5)
    margin_loss = QueryMaskMarginLoss(margin=1.0, weight=0.1)
    
    # 混合精度训练
    scaler = GradScaler()
    
    # 训练循环
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        
        for images, masks, texts in train_loader:
            images, masks = images.to(device), masks.to(device)
            
            # 文本预处理（需自定义 tokenize 方法）
            text_inputs = model.text_encoder.tokenize(texts)
            input_ids = text_inputs["input_ids"].to(device)
            attention_mask = text_inputs["attention_mask"].to(device)
            
            optimizer.zero_grad()
            
            # 混合精度前向
            with autocast():
                pred_masks, scores = model(images, input_ids, attention_mask)
                loss_seg = seg_loss(pred_masks, masks)
                loss_margin = margin_loss(scores)
                loss = loss_seg + loss_margin
            
            # 梯度缩放与反向传播
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
        
        # 验证与保存模型
        if epoch % args.eval_interval == 0:
            val_iou = evaluate(model, val_loader, device)
            torch.save(model.state_dict(), f"{paths.CHECKPOINTS_DIR}/model_epoch_{epoch}.pth")
            print(f"Epoch {epoch}: Loss={total_loss/len(train_loader):.4f}, IoU={val_iou:.4f}")

def evaluate(model, dataloader, device):
    model.eval()
    iou_sum = 0.0
    with torch.no_grad():
        for images, masks, texts in dataloader:
            images, masks = images.to(device), masks.to(device)
            pred_masks, _ = model(images, *process_texts(texts, device))
            iou_sum += calculate_iou(pred_masks, masks)
    return iou_sum / len(dataloader)

def process_texts(texts, device):
    """文本预处理函数（需与模型匹配）"""
    # 实现略，参考 src/models/backbone.py 中的 tokenize 方法
    pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--image_size", type=int, default=480)
    parser.add_argument("--eval_interval", type=int, default=5)
    parser.add_argument("--model_config", type=str, default="configs/lqmformer.yaml")
    args = parser.parse_args()
    train_model(args)