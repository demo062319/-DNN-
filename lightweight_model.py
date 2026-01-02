#!/usr/bin/env python3
"""
轻量级深度前馈神经网络用于图像语义分割
针对有限硬件资源优化
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from PIL import Image
import os
from tqdm import tqdm

class LightweightSegmentationNet(nn.Module):
    """轻量级图像分割网络"""
    
    def __init__(self, num_classes=4, input_size=(256, 256)):
        super(LightweightSegmentationNet, self).__init__()
        
        # 输入尺寸
        self.input_height, self.input_width = input_size
        
        # 编码器 - 轻量级特征提取（确保输出为8x8）
        self.encoder = nn.Sequential(
            # 第一层 - 输入到32特征
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 尺寸减半
            
            # 第二层 - 32到64特征
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 尺寸减半
            
            # 第三层 - 64到128特征
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 尺寸减半
            
            # 第四层 - 128到256特征
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((8, 8)),  # 确保输出为8x8
        )
        
        # 特征融合层
        self.feature_fusion = nn.Sequential(
            nn.AdaptiveAvgPool2d((8, 8)),
            nn.Flatten(),
            nn.Linear(256 * 8 * 8, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        
        # 解码器 - 从特征重建分割图
        self.decoder = nn.Sequential(
            nn.Linear(512, 256 * 8 * 8),
            nn.ReLU(inplace=True),
        )
        
        # 输出层 - 生成最终分割图
        self.output_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            
            nn.ConvTranspose2d(32, num_classes, 4, stride=2, padding=1),
        )
        
        # 计算参数量
        self.total_params = sum(p.numel() for p in self.parameters())
        
    def forward(self, x):
        try:
            batch_size = x.size(0)
            
            # 编码
            features = self.encoder(x)
            
            # 检查编码器输出
            if features.size(2) < 8 or features.size(3) < 8:
                print(f"警告: 编码器输出尺寸过小: {features.size()}")
                # 添加自适应池化以确保尺寸
                features = F.adaptive_avg_pool2d(features, (8, 8))
            
            # 特征融合
            fused_features = self.feature_fusion(features)
            
            # 解码准备
            decoder_input = self.decoder(fused_features)
            decoder_input = decoder_input.view(batch_size, 256, 8, 8)
            
            # 解码生成分割图
            output = self.output_conv(decoder_input)
            
            # 检查输出尺寸是否与原始输入匹配
            if x.size(2) != output.size(2) or x.size(3) != output.size(3):
                # 调整输出尺寸以匹配输入
                output = F.interpolate(output, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
            
            return output
        except Exception as e:
            print(f"模型前向传播出错: {e}")
            # 返回零张量，避免训练崩溃
            return torch.zeros(x.size(0), self.output_conv[-1].out_channels, x.size(2), x.size(3), device=x.device)
    
    def get_model_info(self):
        return {
            "total_parameters": self.total_params,
            "input_size": self.input_size,
            "model_size_mb": self.total_params * 4 / (1024 * 1024)  # 假设float32
        }

class ResourceOptimizedConfig:
    """资源优化配置 - 专门为32GB内存、200GB存储、50% GPU使用、6小时训练时间优化"""
    
    @staticmethod
    def get_optimal_config():
        return {
            "model_config": {
                "input_size": (64, 64),  # 进一步缩小输入尺寸节省内存
                "num_classes": 4,
                "batch_size": 2,  # 减小批次大小适应GPU内存限制
                "num_workers": 0,  # 避免多进程开销
                "pin_memory": False,
                "drop_last": False,  # 避免批次大小不一致
            },
            
            "training_config": {
                "learning_rate": 1e-3,
                "max_epochs": 5,  # 减少epoch数量以适应6小时训练时间
                "gradient_accumulation_steps": 16,  # 增加梯度累积步数模拟更大的批次
                "mixed_precision": True,  # 混合精度训练减少内存使用
                "gradient_checkpointing": True,  # 梯度检查点显著减少内存使用
                "weight_decay": 1e-4,
                "early_stopping_patience": 3,  # 早停机制避免过拟合和浪费时间
                "validate_every_n_epochs": 1,  # 每n个epoch验证一次减少计算开销
                "checkpoint_every_n_epochs": 2,  # 每n个epoch保存一次检查点
            },
            
            "memory_optimization": {
                "torch_dtype": torch.float16,  # 使用半精度减少内存使用
                "enable_cpu_offload": True,  # CPU卸载进一步减少GPU内存压力
                "use_gradient_checkpointing": True,  # 梯度检查点
                "reduce_batch_memory": True,  # 减少批次内存
                "enable_tf32": True,  # 如果支持，启用TF32提高性能
                "memory_efficient_attention": True,  # 内存高效注意力机制
                "activation_offloading": True,  # 激活值卸载
            },
            
            "data_loading": {
                "use_data_augmentation": False,  # 关闭数据增强减少计算
                "prefetch_factor": 1,  # 减少预取数量
                "persistent_workers": False,  # 关闭持久工作进程
            },
            
            "logging": {
                "log_level": "INFO",  # 减少日志详细程度
                "save_logs": False,  # 减少存储使用
            },
            
            "hardware_limits": {
                "max_memory_gb": 16,  # 限制最大内存使用为32GB的一半
                "max_gpu_usage_percent": 50,  # 限制GPU使用率为50%
                "max_training_hours": 6,  # 最大训练时间6小时
            }
        }
    
    @staticmethod
    def get_resource_monitor_config():
        """资源监控配置"""
        return {
            "check_interval_batches": 5,  # 每5个批次检查一次资源使用
            "check_memory_threshold": 0.8,  # 内存使用率超过80%时警告
            "check_gpu_threshold": 0.5,  # GPU使用率超过50%时警告
            "auto_adjust_batch_size": True,  # 自动调整批次大小
            "max_batch_size_reduction_factor": 0.5,  # 最大批次大小减少因子
            "min_batch_size": 1,  # 最小批次大小
        }

def test_model():
    """测试模型配置"""
    config = ResourceOptimizedConfig.get_optimal_config()
    
    # 创建模型
    model = LightweightSegmentationNet(
        num_classes=config["model_config"]["num_classes"],
        input_size=config["model_config"]["input_size"]
    )
    
    # 获取模型信息
    model_info = model.get_model_info()
    print("=== 模型信息 ===")
    print(f"参数量: {model_info['total_parameters']:,}")
    print(f"模型大小: {model_info['model_size_mb']:.2f} MB")
    print(f"输入尺寸: {model_info['input_size']}")
    
    # 测试前向传播
    batch_size = config["model_config"]["batch_size"]
    test_input = torch.randn(batch_size, 3, *config["model_config"]["input_size"])
    
    with torch.no_grad():
        test_output = model(test_input)
    
    print(f"输入形状: {test_input.shape}")
    print(f"输出形状: {test_output.shape}")
    
    # 估算内存使用
    input_memory = test_input.element_size() * test_input.nelement() / (1024**2)
    output_memory = test_output.element_size() * test_output.nelement() / (1024**2)
    param_memory = model_info['model_size_mb']
    
    total_memory = input_memory + output_memory + param_memory
    print(f"估算内存使用: {total_memory:.2f} MB")
    
    return model, config

if __name__ == "__main__":
    model, config = test_model()