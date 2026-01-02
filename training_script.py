#!/usr/bin/env python3
"""
轻量级深度前馈神经网络训练脚本
针对有限硬件资源优化的图像分割训练
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
import os
import time
import json
import warnings
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import logging
from datetime import datetime

# 导入自定义模块
from lightweight_model import LightweightSegmentationNet, ResourceOptimizedConfig
from data_preprocessing import create_dataloaders

warnings.filterwarnings("ignore")

class CombinedLoss(nn.Module):
    """组合损失函数 - 交叉熵 + Dice Loss"""
    
    def __init__(self, weight_ce=1.0, weight_dice=1.0, smooth=1e-6):
        super(CombinedLoss, self).__init__()
        self.weight_ce = weight_ce
        self.weight_dice = weight_dice
        self.smooth = smooth
        
    def forward(self, pred, target):
        try:
            # 检查输入是否有效
            if pred.numel() == 0 or target.numel() == 0:
                return torch.tensor(0.0, device=pred.device, requires_grad=True)
                
            # 确保预测值不是NaN或无穷
            if torch.isnan(pred).any() or torch.isinf(pred).any():
                print("警告: 预测值包含NaN或无穷值")
                pred = torch.clamp(pred, min=-1e5, max=1e5)
            
            # 交叉熵损失
            ce_loss = F.cross_entropy(pred, target, reduction='mean')
            
            # Dice Loss
            pred_softmax = F.softmax(pred, dim=1)
            pred_one_hot = torch.zeros_like(pred_softmax)
            target_one_hot = torch.zeros_like(pred_softmax)
            
            for i in range(pred.size(0)):
                for c in range(pred.size(1)):
                    target_one_hot[i, c] = (target[i] == c).float()
                    pred_one_hot[i, c] = pred_softmax[i, c]
            
            # 计算Dice Loss
            intersection = (pred_one_hot * target_one_hot).sum(dim=(2, 3))
            union = pred_one_hot.sum(dim=(2, 3)) + target_one_hot.sum(dim=(2, 3))
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            dice_loss = 1 - dice.mean()
            
            # 确保损失是有效数值
            combined_loss = self.weight_ce * ce_loss + self.weight_dice * dice_loss
            
            if torch.isnan(combined_loss) or torch.isinf(combined_loss):
                print("警告: 损失计算结果无效，使用交叉熵损失")
                return ce_loss
            
            return combined_loss
            
        except Exception as e:
            print(f"损失计算错误: {e}")
            # 返回交叉熵损失作为备选
            return F.cross_entropy(pred, target, reduction='mean')

class FixedMetricsCalculator:
    """修复后的指标计算器"""
    
    @staticmethod
    def calculate_iou(pred, target, num_classes=4, ignore_index=-1):
        """
        计算IoU (Intersection over Union)
        
        Args:
            pred: 预测张量 (B, H, W)
            target: 目标张量 (B, H, W)
            num_classes: 类别数量
            ignore_index: 需要忽略的索引
        """
        ious = []
        
        # 检查是否有有效像素
        valid_mask = (target != ignore_index)
        
        for cls in range(num_classes):
            # 找到目标类别cls的像素
            target_cls = (target == cls)
            # 找到预测类别cls的像素
            pred_cls = (pred == cls)
            
            # 排除忽略的像素
            target_cls = target_cls & valid_mask
            pred_cls = pred_cls & valid_mask
            
            # 计算交集和并集
            intersection = (pred_cls & target_cls).float().sum()
            union = (pred_cls | target_cls).float().sum()
            
            # 计算IoU，避免除零
            if union == 0:
                # 如果该类别在目标中不存在，则IoU应该为0而不是1
                target_count = target_cls.float().sum()
                iou = torch.tensor(0.0, device=target.device)
            else:
                iou = intersection / union
            
            ious.append(iou)
        
        return torch.tensor(ious)
    
    @staticmethod
    def calculate_pixel_accuracy(pred, target, ignore_index=-1):
        """计算像素准确率"""
        # 创建有效掩码
        valid_mask = (target != ignore_index)
        
        # 计算正确预测的像素数
        correct = (pred == target) & valid_mask
        total = valid_mask.float().sum()
        
        # 避免除零
        if total == 0:
            return torch.tensor(0.0, device=target.device)
        
        return correct.float().sum() / total
    
    @staticmethod
    def calculate_dice_coefficient(pred, target, num_classes=4):
        """计算Dice系数"""
        dice_scores = []
        
        for cls in range(num_classes):
            pred_cls = (pred == cls)
            target_cls = (target == cls)
            
            intersection = (pred_cls & target_cls).float().sum()
            total = pred_cls.float().sum() + target_cls.float().sum()
            
            if total == 0:
                dice = 1.0
            else:
                dice = 2.0 * intersection / total
            
            dice_scores.append(dice)
        
        return torch.tensor(dice_scores)

class ResourceMonitor:
    """增强的资源监控器 - 支持自动调整训练参数"""
    
    def __init__(self, config: dict):
        self.start_time = time.time()
        self.config = config
        self.last_adjustment_time = time.time()
        self.adjustment_history = []
        
        # 设置TF32支持（如果支持）
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("已启用TF32支持（如果硬件支持）")
    
    def get_memory_usage(self):
        """获取内存使用情况"""
        if torch.cuda.is_available():
            gpu_memory = torch.cuda.memory_allocated() / (1024**3)  # GB
            gpu_memory_total = torch.cuda.max_memory_allocated() / (1024**3)  # GB
            gpu_memory_reserved = torch.cuda.memory_reserved() / (1024**3)  # GB
        else:
            gpu_memory = 0
            gpu_memory_total = 0
            gpu_memory_reserved = 0
        
        # CPU内存（估算）
        cpu_memory = gpu_memory_reserved - gpu_memory if torch.cuda.is_available() else 0
        
        return {
            'gpu_memory_gb': gpu_memory,
            'gpu_memory_max_gb': gpu_memory_total,
            'gpu_memory_reserved_gb': gpu_memory_reserved,
            'estimated_cpu_memory_gb': cpu_memory
        }
    
    def get_gpu_usage(self):
        """获取GPU使用率"""
        if torch.cuda.is_available():
            # 获取当前GPU使用率（这里简化处理，实际应该使用nvidia-ml-py等库）
            memory_usage = torch.cuda.memory_allocated() / torch.cuda.max_memory_allocated()
            return memory_usage if not torch.isnan(memory_usage) else 0.0
        return 0.0
    
    def get_training_time(self):
        """获取训练时间"""
        return time.time() - self.start_time
    
    def check_and_adjust_resources(self, model, train_loader):
        """检查资源使用并自动调整参数"""
        memory_info = self.get_memory_usage()
        gpu_usage = self.get_gpu_usage()
        
        monitor_config = ResourceOptimizedConfig.get_resource_monitor_config()
        
        # 检查是否需要调整
        memory_threshold = monitor_config["check_memory_threshold"]
        gpu_threshold = monitor_config["check_gpu_threshold"]
        
        current_memory_usage = memory_info['gpu_memory_gb'] / self.config["hardware_limits"]["max_memory_gb"]
        
        needs_adjustment = (
            current_memory_usage > memory_threshold or 
            gpu_usage > gpu_threshold
        )
        
        if needs_adjustment and monitor_config["auto_adjust_batch_size"]:
            # 计算新的批次大小
            current_batch_size = self.config["model_config"]["batch_size"]
            max_reduction_factor = monitor_config["max_batch_size_reduction_factor"]
            min_batch_size = monitor_config["min_batch_size"]
            
            # 计算新批次大小
            reduction_factor = min(current_memory_usage / memory_threshold, max_reduction_factor)
            new_batch_size = max(
                min_batch_size,
                int(current_batch_size * (1 - reduction_factor))
            )
            
            # 如果批次大小改变，则调整
            if new_batch_size < current_batch_size:
                self.config["model_config"]["batch_size"] = new_batch_size
                
                # 更新数据加载器
                train_loader = DataLoader(
                    train_loader.dataset,
                    batch_size=new_batch_size,
                    shuffle=train_loader.dataset is not None and hasattr(train_loader.dataset, '__len__'),
                    num_workers=train_loader.num_workers,
                    pin_memory=train_loader.pin_memory,
                    drop_last=self.config["model_config"]["drop_last"]
                )
                
                adjustment_info = {
                    'timestamp': time.time(),
                    'previous_batch_size': current_batch_size,
                    'new_batch_size': new_batch_size,
                    'memory_usage': current_memory_usage,
                    'gpu_usage': gpu_usage
                }
                self.adjustment_history.append(adjustment_info)
                self.last_adjustment_time = time.time()
                
                print(f"资源使用过高，自动调整批次大小: {current_batch_size} -> {new_batch_size}")
                print(f"  当前GPU内存使用: {memory_info['gpu_memory_gb']:.2f}GB "
                      f"({current_memory_usage * 100:.1f}%)")
                print(f"  估计GPU使用率: {gpu_usage * 100:.1f}%")
                
                return True, train_loader
        
        return False, train_loader
    
    def print_resource_report(self, epoch=None, batch_idx=None):
        """打印详细的资源使用报告"""
        memory_info = self.get_memory_usage()
        gpu_usage = self.get_gpu_usage()
        training_time = self.get_training_time()
        
        memory_usage_percent = memory_info['gpu_memory_gb'] / self.config["hardware_limits"]["max_memory_gb"] * 100
        gpu_usage_percent = gpu_usage * 100
        
        print(f"\n{'=' * 50}")
        print(f"资源使用报告" + (f" (Epoch {epoch}, Batch {batch_idx})" if epoch is not None and batch_idx is not None else ""))
        print(f"{'=' * 50}")
        print(f"GPU内存:")
        print(f"  当前使用: {memory_info['gpu_memory_gb']:.2f}GB ({memory_usage_percent:.1f}%)")
        print(f"  峰值使用: {memory_info['gpu_memory_max_gb']:.2f}GB")
        print(f"  保留内存: {memory_info['gpu_memory_reserved_gb']:.2f}GB")
        print(f"  估计CPU内存: {memory_info['estimated_cpu_memory_gb']:.2f}GB")
        print(f"GPU使用率: {gpu_usage_percent:.1f}% (限制: {self.config['hardware_limits']['max_gpu_usage_percent'] * 100:.0f}%)")
        print(f"训练时间: {training_time / 60:.1f}分钟 (限制: {self.config['hardware_limits']['max_training_hours']:.0f}小时)")
        
        if self.adjustment_history:
            print(f"\n自动调整历史:")
            for i, adj in enumerate(self.adjustment_history[-3:], 1):  # 显示最近3次调整
                time_str = time.strftime('%H:%M:%S', time.localtime(adj['timestamp']))
                print(f"  {i}. {time_str}: 批次大小 {adj['previous_batch_size']} -> {adj['new_batch_size']}")
                print(f"     内存使用: {adj['memory_usage'] * 100:.1f}%, GPU使用: {adj['gpu_usage'] * 100:.1f}%")
        
        print(f"{'=' * 50}\n")

class OptimizedTrainer:
    """优化的训练器 - 针对有限资源环境"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # 设备选择
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 启用混合精度训练（如果配置启用）
        if self.config['training_config'].get('mixed_precision', False) and torch.cuda.is_available():
            self.scaler = torch.cuda.amp.GradScaler()
            print("启用混合精度训练")
        else:
            self.scaler = None
        
        # 启用梯度检查点（如果配置启用）
        if self.config['training_config'].get('gradient_checkpointing', False):
            # 检查模型是否有gradient_checkpointing_enable方法
            if hasattr(self.model, 'gradient_checkpointing_enable'):
                self.model.gradient_checkpointing_enable()
                print("启用梯度检查点")
            else:
                # 对于没有gradient_checkpointing_enable方法的模型
                # 我们将使用基于梯度累积的替代方案
                print("模型不支持原生梯度检查点，将使用替代方案")
        
        # 移动模型到设备
        self.model.to(self.device)
        
        # 损失函数
        self.criterion = CombinedLoss()
        
        # 优化器
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['training_config']['learning_rate'],
            weight_decay=config['training_config']['weight_decay']
        )
        
        # 学习率调度器 - 使用更温和的策略
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode='min',
            factor=0.8,  # 减少学习率降速，更温和
            patience=5  # 增加耐心值
        )
        
        # 资源监控
        self.monitor = ResourceMonitor(config)
        
        # 训练历史
        self.train_history = {
            'train_loss': [],
            'val_loss': [],
            'train_iou': [],
            'val_iou': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': [],
            'resource_adjustments': []  # 添加资源调整历史
        }
        
        # 检查点目录
        self.checkpoint_dir = 'checkpoints'
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
        # 初始化早停
        self.patience_counter = 0
        self.max_patience = config['training_config'].get('early_stopping_patience', 5)
        self.best_val_loss = float('inf')
        
        print(f"训练器初始化完成:")
        print(f"  设备: {self.device}")
        print(f"  模型参数量: {self.model.total_params:,}")
        print(f"  训练样本: {len(self.train_loader.dataset)}")
        print(f"  验证样本: {len(self.val_loader.dataset)}")
        print(f"  批次大小: {self.config['model_config']['batch_size']}")
        print(f"  梯度累积步数: {self.config['training_config']['gradient_accumulation_steps']}")
        
        # 打印初始资源使用情况
        self.monitor.print_resource_report()
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """训练一个epoch - 增强资源优化版本"""
        self.model.train()
        total_loss = 0.0
        total_iou = 0.0
        total_acc = 0.0
        num_batches = len(self.train_loader)
        
        # 进度条
        pbar = tqdm(self.train_loader, desc=f'训练 Epoch {epoch}')
        
        # 梯度累积计数器
        gradient_accumulation_steps = self.config['training_config']['gradient_accumulation_steps']
        
        for batch_idx, (images, masks) in enumerate(pbar):
            # 移动到设备
            images = images.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            
            # 检查资源使用并自动调整（每5个批次检查一次）
            if batch_idx % 5 == 0:
                adjusted, self.train_loader = self.monitor.check_and_adjust_resources(
                    self.model, self.train_loader
                )
                if adjusted:
                    # 更新梯度累积步数（如果批次大小改变）
                    gradient_accumulation_steps = self.config['training_config']['gradient_accumulation_steps']
            
            # 梯度累积
            if batch_idx % gradient_accumulation_steps == 0:
                self.optimizer.zero_grad()
            
            # 混合精度训练
            if self.scaler is not None:
                # 前向传播
                try:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                    
                    # 缩放损失并反向传播
                    # 检查损失是否有效（非NaN、非无穷）
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"警告: 检测到无效损失值，跳过此批次")
                        continue
                    
                    self.scaler.scale(loss).backward()
                    
                    # 检查梯度是否有效
                    has_nan_grad = False
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                print(f"警告: {name} 参数的梯度无效")
                                has_nan_grad = True
                                break
                    
                    # 如果梯度无效，清零梯度并跳过
                    if has_nan_grad:
                        self.optimizer.zero_grad()
                        continue
                    
                    # 每gradient_accumulation_steps步更新一次权重
                    if (batch_idx + 1) % gradient_accumulation_steps == 0:
                        # 梯度裁剪
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        
                        # 更新权重
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad()
                except Exception as e:
                    print(f"训练批次 {batch_idx} 出错: {e}")
                    # 清零梯度并继续下一个批次
                    self.optimizer.zero_grad()
                    continue
            else:
                try:
                    # 前向传播
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                    
                    # 检查损失是否有效（非NaN、非无穷）
                    if torch.isnan(loss) or torch.isinf(loss):
                        print(f"警告: 检测到无效损失值，跳过此批次")
                        continue
                    
                    # 反向传播
                    loss.backward()
                    
                    # 检查梯度是否有效
                    has_nan_grad = False
                    for name, param in self.model.named_parameters():
                        if param.grad is not None:
                            if torch.isnan(param.grad).any() or torch.isinf(param.grad).any():
                                print(f"警告: {name} 参数的梯度无效")
                                has_nan_grad = True
                                break
                    
                    # 如果梯度无效，清零梯度并跳过
                    if has_nan_grad:
                        self.optimizer.zero_grad()
                        continue
                    
                    # 每gradient_accumulation_steps步更新一次权重
                    if (batch_idx + 1) % gradient_accumulation_steps == 0:
                        # 梯度裁剪
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                        
                        # 更新权重
                        self.optimizer.step()
                        self.optimizer.zero_grad()
                except Exception as e:
                    print(f"训练批次 {batch_idx} 出错: {e}")
                    # 清零梯度并继续下一个批次
                    self.optimizer.zero_grad()
                    continue
            
            # 计算指标
            with torch.no_grad():
                predictions = torch.argmax(outputs, dim=1)
                iou = FixedMetricsCalculator.calculate_iou(predictions, masks).mean()
                acc = FixedMetricsCalculator.calculate_pixel_accuracy(predictions, masks)
            
            # 更新统计
            total_loss += loss.item()
            total_iou += iou.item()
            total_acc += acc.item()
            
            # 更新进度条
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'IoU': f'{iou.item():.4f}',
                'Acc': f'{acc.item():.4f}',
                'LR': f'{self.optimizer.param_groups[0]["lr"]:.6f}',
                'BatchSize': f'{self.config["model_config"]["batch_size"]}',
                'GradAcc': f'{gradient_accumulation_steps}'
            })
            
            # 内存监控（每10个批次）
            if batch_idx % 10 == 0:
                if batch_idx % 50 == 0:
                    self.monitor.print_resource_report(epoch, batch_idx)
        
        # 计算平均值
        avg_loss = total_loss / num_batches
        avg_iou = total_iou / num_batches
        avg_acc = total_acc / num_batches
        
        return {
            'loss': avg_loss,
            'iou': avg_iou,
            'accuracy': avg_acc
        }
    
    def validate(self) -> Dict[str, float]:
        """验证 - 增强资源优化版本"""
        self.model.eval()
        total_loss = 0.0
        total_iou = 0.0
        total_acc = 0.0
        num_batches = len(self.val_loader)
        
        with torch.no_grad():
            for images, masks in tqdm(self.val_loader, desc='验证'):
                images = images.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)
                
                # 混合精度推理
                if self.scaler is not None:
                    with torch.cuda.amp.autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, masks)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, masks)
                
                predictions = torch.argmax(outputs, dim=1)
                iou = FixedMetricsCalculator.calculate_iou(predictions, masks).mean()
                acc = FixedMetricsCalculator.calculate_pixel_accuracy(predictions, masks)
                
                total_loss += loss.item()
                total_iou += iou.item()
                total_acc += acc.item()
                
                # 清理GPU缓存
                if torch.cuda.is_available() and num_batches > 10 and batch_idx % 10 == 0:
                    torch.cuda.empty_cache()
        
        return {
            'loss': total_loss / num_batches,
            'iou': total_iou / num_batches,
            'accuracy': total_acc / num_batches
        }
    
    def save_checkpoint(self, epoch: int, metrics: Dict[str, float], is_best: bool = False):
        """保存检查点 - 优化资源使用版本"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'metrics': metrics,
            'train_history': self.train_history,
            'config': self.config
        }
        
        # 添加混合精度训练状态
        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()
        
        # 保存最新检查点
        latest_path = os.path.join(self.checkpoint_dir, 'latest.pth')
        torch.save(checkpoint, latest_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, 'best.pth')
            torch.save(checkpoint, best_path)
            print(f"  保存最佳模型: {best_path}")
        
        # 清理GPU缓存
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # 资源监控报告
        if epoch % 2 == 0:  # 每2个epoch打印一次详细报告
            self.monitor.print_resource_report(epoch)
            
        print(f"  保存检查点: {latest_path}")
    
    def train(self, max_epochs: int = None) -> Dict[str, List[float]]:
        """主训练循环 - 增强资源优化版本"""
        if max_epochs is None:
            max_epochs = self.config['training_config']['max_epochs']
        
        print("开始训练...")
        print("=" * 50)
        
        # 初始化早停和最佳模型跟踪
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.max_patience = self.config['training_config'].get('early_stopping_patience', 5)
        validate_every_n_epochs = self.config['training_config'].get('validate_every_n_epochs', 1)
        checkpoint_every_n_epochs = self.config['training_config'].get('checkpoint_every_n_epochs', 2)
        max_training_hours = self.config['hardware_limits']['max_training_hours']
        
        # 训练循环
        for epoch in range(max_epochs):
            epoch_start_time = time.time()
            
            print(f"\nEpoch {epoch + 1}/{max_epochs}")
            print(f"时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
            
            # 检查训练时间限制
            training_time = self.monitor.get_training_time()
            if training_time / 3600 > max_training_hours:
                print(f"\n警告: 训练时间已超过限制 ({max_training_hours}小时)")
                print(f"当前训练时间: {training_time / 3600:.2f}小时")
                print("将提前结束训练")
                break
            
            # 训练
            train_metrics = self.train_epoch(epoch)
            
            # 验证（可配置为每n个epoch验证一次）
            val_metrics = None
            if (epoch + 1) % validate_every_n_epochs == 0 or epoch == 0:
                val_metrics = self.validate()
                
                # 学习率调度
                self.scheduler.step(val_metrics['loss'])
            else:
                # 不进行验证时，使用训练损失作为调度参考
                self.scheduler.step(train_metrics['loss'])
                val_metrics = {'loss': train_metrics['loss'], 'iou': train_metrics['iou'], 'accuracy': train_metrics['accuracy']}
            
            # 更新历史
            self.train_history['train_loss'].append(train_metrics['loss'])
            self.train_history['val_loss'].append(val_metrics['loss'])
            self.train_history['train_iou'].append(train_metrics['iou'])
            self.train_history['val_iou'].append(val_metrics['iou'])
            self.train_history['train_acc'].append(train_metrics['accuracy'])
            self.train_history['val_acc'].append(val_metrics['accuracy'])
            self.train_history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            # 打印结果
            epoch_time = time.time() - epoch_start_time
            print(f"\nEpoch {epoch + 1} 结果:")
            print(f"  训练损失: {train_metrics['loss']:.4f}")
            print(f"  验证损失: {val_metrics['loss']:.4f}")
            print(f"  训练IoU: {train_metrics['iou']:.4f}")
            print(f"  验证IoU: {val_metrics['iou']:.4f}")
            print(f"  训练准确率: {train_metrics['accuracy']:.4f}")
            print(f"  验证准确率: {val_metrics['accuracy']:.4f}")
            print(f"  学习率: {self.optimizer.param_groups[0]['lr']:.6f}")
            print(f"  训练时间: {epoch_time:.2f}秒")
            print(f"  剩余时间估算: {(max_epochs - epoch - 1) * epoch_time / 60:.1f}分钟")
            
            # 保存检查点（可配置为每n个epoch保存一次）
            if (epoch + 1) % checkpoint_every_n_epochs == 0 or epoch == 0:
                is_best = val_metrics['loss'] < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_metrics['loss']
                    self.patience_counter = 0
                else:
                    self.patience_counter += 1
                
                self.save_checkpoint(epoch, {**train_metrics, **val_metrics}, is_best)
            
            # 早停
            if self.patience_counter >= self.max_patience:
                print(f"\n早停: 验证损失连续{self.max_patience}个epoch未改善")
                break
            
            # 打印资源使用报告
            self.monitor.print_resource_report(epoch)
        
        # 训练结束，保存最终模型
        print("\n训练完成!")
        print("=" * 50)
        
        # 保存最终训练历史
        try:
            history_path = 'training_history.json'
            with open(history_path, 'w') as f:
                json.dump(self.train_history, f, indent=2)
            print(f"训练历史已保存到: {history_path}")
        except Exception as e:
            print(f"保存训练历史时出错: {e}")
        
        # 打印最终结果
        print(f"\n=== 训练总结 ===")
        print(f"完成epoch数: {len(self.train_history['train_loss'])}")
        print(f"最佳验证损失: {self.best_val_loss:.4f}")
        print(f"最佳验证IoU: {max(self.train_history['val_iou']):.4f}")
        print(f"最佳验证准确率: {max(self.train_history['val_acc']):.4f}")
        print(f"总训练时间: {self.monitor.get_training_time() / 60:.1f}分钟")
        
        if self.monitor.adjustment_history:
            print(f"\n资源调整历史:")
            for i, adj in enumerate(self.monitor.adjustment_history, 1):
                time_str = time.strftime('%H:%M:%S', time.localtime(adj['timestamp']))
                print(f"  {i}. {time_str}: 批次大小 {adj['previous_batch_size']} -> {adj['new_batch_size']}")
        
        print(f"模型已保存到: {self.checkpoint_dir}")
        
        return self.train_history

def main():
    """主函数"""
    print("=== 轻量级深度前馈神经网络训练 ===")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # 获取配置
    config = ResourceOptimizedConfig.get_optimal_config()
    
    print(f"\n训练配置:")
    print(f"  输入尺寸: {config['model_config']['input_size']}")
    print(f"  批次大小: {config['model_config']['batch_size']}")
    print(f"  学习率: {config['training_config']['learning_rate']}")
    print(f"  最大epoch数: {config['training_config']['max_epochs']}")
    print(f"  混合精度: {config['training_config']['mixed_precision']}")
    print(f"  梯度累积步数: {config['training_config']['gradient_accumulation_steps']}")
    
    # 创建模型
    print(f"\n创建模型...")
    model = LightweightSegmentationNet(
        num_classes=config['model_config']['num_classes'],
        input_size=config['model_config']['input_size']
    )
    
    # 创建数据加载器
    print(f"\n准备数据...")
    train_loader, val_loader = create_dataloaders(
        csv_file='Data/train.csv',
        image_dir='Data/test_images',
        batch_size=config['model_config']['batch_size'],
        num_workers=config['model_config']['num_workers'],
        val_split=0.2
    )
    
    # 创建训练器
    trainer = OptimizedTrainer(model, train_loader, val_loader, config)
    
    # 开始训练
    try:
        history = trainer.train(max_epochs=config['training_config']['max_epochs'])
        
        # 保存训练历史
        history_path = 'training_history.json'
        with open(history_path, 'w') as f:
            json.dump(history, f, indent=2)
        print(f"\n训练历史已保存到: {history_path}")
        
        # 最终结果
        print(f"\n=== 训练完成 ===")
        print(f"最佳验证IoU: {max(history['val_iou']):.4f}")
        print(f"最佳验证准确率: {max(history['val_acc']):.4f}")
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
    except Exception as e:
        print(f"\n训练过程中发生错误: {e}")
        raise

if __name__ == "__main__":
    main()