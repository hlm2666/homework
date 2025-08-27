# 模型配置
MODEL_CONFIG = {
    # 编码器配置
    "swin_type": "microsoft/swin-base-patch4-window12-384",
    "bert_type": "bert-base-uncased",
    
    # GMMF 配置
    "vis_dim": 768,
    "txt_dim": 768,
    "hidden_dim": 256,
    "num_heads": 8,
    
    # DQM 配置
    "num_queries": 100,
    "embed_dim": 256,
    "top_p": 0.2,
    
    # Transformer 配置
    "num_layers": 3,
    "d_model": 256,
    "nhead": 8,
    "dim_feedforward": 1024,
    "dropout": 0.1,
    
    # 训练配置
    "lr": 1e-4,
    "weight_decay": 0.01,
    "batch_size": 8,
    "epochs": 100,
    
    # 损失权重
    "seg_loss_weight": 1.0,
    "margin_loss_weight": 0.1,
    "dice_weight": 0.5,
    "margin": 1.0
}