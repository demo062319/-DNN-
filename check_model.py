import torch
import os

# 模型检查点文件路径
model_path = "checkpoints/latest.pth"

# 检查文件是否存在
if not os.path.exists(model_path):
    print(f"模型文件不存在: {model_path}")
    exit(1)

try:
    # 加载模型检查点
    checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
    
    # 检查检查点的内容
    print("模型检查点内容:")
    for key in checkpoint.keys():
        print(f"  {key}: {type(checkpoint[key])}")
    
    # 检查特定的训练状态信息
    if 'epoch' in checkpoint:
        print(f"当前epoch: {checkpoint['epoch']}")
    
    if 'step' in checkpoint:
        print(f"当前步数: {checkpoint['step']}")
    
    if 'loss' in checkpoint:
        print(f"当前损失: {checkpoint['loss']}")
    
    if 'learning_rate' in checkpoint:
        print(f"当前学习率: {checkpoint['learning_rate']}")
    
    if 'train_history' in checkpoint:
        print(f"训练历史存在，包含 {len(checkpoint['train_history']['train_loss'])} 个记录")
        
        if 'val_loss' in checkpoint['train_history']:
            print(f"  训练损失: {checkpoint['train_history']['train_loss'][-5:]}")
            print(f"  验证损失: {checkpoint['train_history']['val_loss'][-5:]}")
            print(f"  验证IoU: {checkpoint['train_history']['val_iou'][-5:]}")
            print(f"  验证准确率: {checkpoint['train_history']['val_acc'][-5:]}")

except Exception as e:
    print(f"加载模型检查点时出错: {e}")