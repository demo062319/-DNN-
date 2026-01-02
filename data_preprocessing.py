#!/usr/bin/env python3
"""
数据预处理模块 - 处理图像分割任务的数据
包括RLE编码解析和图像预处理
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import numpy as np
import pandas as pd
from PIL import Image
import os
import cv2
from typing import Tuple, List, Optional
import warnings
warnings.filterwarnings("ignore")

def rle_decode(mask_rle: str, img_shape: Tuple[int, int] = (256, 1600)) -> np.ndarray:
    """
    解码RLE编码的掩码
    
    Args:
        mask_rle: RLE编码字符串
        img_shape: 图像形状 (height, width)
    
    Returns:
        解码后的掩码数组
    """
    if pd.isna(mask_rle) or mask_rle == '':
        return np.zeros(img_shape, dtype=np.uint8)
    
    # 解析RLE编码
    starts = []
    lengths = []
    
    rle_numbers = [int(x) for x in mask_rle.split()]
    
    for i in range(0, len(rle_numbers), 2):
        starts.append(rle_numbers[i])
        lengths.append(rle_numbers[i + 1])
    
    # 创建掩码
    mask = np.zeros(img_shape[0] * img_shape[1], dtype=np.uint8)
    
    for start, length in zip(starts, lengths):
        end = start + length
        mask[start:end] = 1
    
    # 重塑为图像形状
    mask = mask.reshape(img_shape[0], img_shape[1])
    
    return mask

def rle_encode(mask: np.ndarray) -> str:
    """
    将掩码编码为RLE格式
    
    Args:
        mask: 二值掩码数组
    
    Returns:
        RLE编码字符串
    """
    # 将掩码展平
    pixels = mask.flatten()
    
    # 计算连续像素段
    runs = []
    current_run = 0
    current_pixel = 0
    
    for pixel in pixels:
        if pixel != current_pixel:
            if current_run > 0:
                runs.append((current_run, current_pixel))
            current_run = 1
            current_pixel = pixel
        else:
            current_run += 1
    
    # 添加最后一段
    if current_run > 0:
        runs.append((current_run, current_pixel))
    
    # 生成RLE字符串
    rle = []
    for length, pixel in runs:
        if pixel == 1:
            if len(rle) == 0:
                rle.append(f"0 {length}")
            else:
                # 计算累积位置
                pos = sum([int(x.split()[1]) for x in rle]) + sum([int(x.split()[0]) for x in rle])
                rle.append(f"{pos} {length}")
    
    return " ".join(rle) if rle else ""

class SegmentationDataset(Dataset):
    """图像分割数据集"""
    
    def __init__(
        self, 
        csv_file: str, 
        image_dir: str,
        transform=None,
        target_size: Tuple[int, int] = (128, 128),
        mode: str = 'train'
    ):
        """
        Args:
            csv_file: 包含图像ID和RLE编码的CSV文件
            image_dir: 图像目录
            transform: 图像变换
            target_size: 目标图像尺寸
            mode: 'train' 或 'val'
        """
        self.data = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.transform = transform
        self.target_size = target_size
        self.mode = mode
        
        # 过滤掉空的RLE编码
        self.data = self.data[self.data['EncodedPixels'].notna() & 
                             (self.data['EncodedPixels'] != '')]
        
        # 获取所有唯一的图像ID
        self.image_ids = self.data['ImageId'].unique()
        
        print(f"数据集信息:")
        print(f"  总记录数: {len(self.data)}")
        print(f"  唯一图像数: {len(self.image_ids)}")
        print(f"  类别分布: {self.data['ClassId'].value_counts().sort_index().to_dict()}")
    
    def __len__(self):
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image_id = self.image_ids[idx]
        
        # 加载图像
        image_path = os.path.join(self.image_dir, f"{image_id}")
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"无法加载图像 {image_id}: {e}")
            # 返回零张量
            image = Image.new('RGB', (1600, 256), (0, 0, 0))
        
        # 调整图像尺寸
        image = image.resize((self.target_size[1], self.target_size[0]), Image.Resampling.LANCZOS)
        
        # 获取该图像的所有掩码
        image_masks = self.data[self.data['ImageId'] == image_id]
        
        # 创建组合掩码 (4个类别)
        combined_mask = np.zeros(self.target_size, dtype=np.uint8)
        
        for _, row in image_masks.iterrows():
            class_id = int(row['ClassId'])
            mask_rle = str(row['EncodedPixels'])
            
            # 解码单个掩码
            single_mask = rle_decode(mask_rle, (256, 1600))
            
            # 调整掩码尺寸
            single_mask = cv2.resize(single_mask, self.target_size, interpolation=cv2.INTER_NEAREST)
            
            # 将该类别标记为对应值
            combined_mask[single_mask == 1] = class_id
        
        # 应用变换
        if self.transform:
            # 分别处理图像和掩码
            image = self.transform(image)
            mask = Image.fromarray(combined_mask)
            mask = transforms.Resize(self.target_size, interpolation=Image.NEAREST)(mask)
            mask = transforms.ToTensor()(mask)
            mask = mask.squeeze(0).long()  # 移除通道维度，转换为long类型
        else:
            # 默认变换
            image = transforms.ToTensor()(image)
            mask = torch.from_numpy(combined_mask).long()
        
        return image, mask

def get_transforms(mode: str = 'train'):
    """获取数据变换"""
    if mode == 'train':
        # 训练时的数据增强
        transform_list = [
            transforms.Resize((128, 128)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
    else:
        # 验证时的变换
        transform_list = [
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
    
    # 使用lambda函数替代Compose
    def transform_fn(image):
        for t in transform_list:
            image = t(image)
        return image
    
    return transform_fn

def create_dataloaders(
    csv_file: str,
    image_dir: str,
    batch_size: int = 4,
    num_workers: int = 0,
    val_split: float = 0.2
) -> Tuple[DataLoader, DataLoader]:
    """创建训练和验证数据加载器"""
    
    # 创建完整数据集
    full_dataset = SegmentationDataset(
        csv_file=csv_file,
        image_dir=image_dir,
        transform=get_transforms('train'),
        target_size=(128, 128)
    )
    
    # 划分训练集和验证集
    train_size = int(len(full_dataset) * (1 - val_split))
    val_size = len(full_dataset) - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # 设置验证集的变换
    val_dataset.dataset.transform = get_transforms('val')
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # 避免内存问题
        collate_fn=collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        collate_fn=collate_fn
    )
    
    print(f"数据加载器创建完成:")
    print(f"  训练集: {len(train_dataset)} 个样本")
    print(f"  验证集: {len(val_dataset)} 个样本")
    print(f"  批次大小: {batch_size}")
    
    return train_loader, val_loader

def collate_fn(batch):
    """自定义批处理函数"""
    images = torch.stack([item[0] for item in batch])
    masks = torch.stack([item[1] for item in batch])
    
    return images, masks

def test_data_preprocessing():
    """测试数据预处理"""
    print("=== 测试数据预处理 ===")
    
    # 创建小样本测试
    dataset = SegmentationDataset(
        csv_file='Data/train.csv',
        image_dir='Data/test_images',
        transform=get_transforms('train'),
        target_size=(128, 128)
    )
    
    # 获取单个样本
    image, mask = dataset[0]
    
    print(f"图像张量形状: {image.shape}")
    print(f"掩码张量形状: {mask.shape}")
    print(f"图像数据类型: {image.dtype}")
    print(f"掩码数据类型: {mask.dtype}")
    print(f"掩码唯一值: {mask.unique().tolist()}")
    
    # 测试数据加载器
    train_loader, val_loader = create_dataloaders(
        csv_file='Data/train.csv',
        image_dir='Data/test_images',
        batch_size=2,
        num_workers=0,
        val_split=0.1
    )
    
    # 测试批次
    for batch_idx, (images, masks) in enumerate(train_loader):
        print(f"批次 {batch_idx}:")
        print(f"  图像形状: {images.shape}")
        print(f"  掩码形状: {masks.shape}")
        
        if batch_idx >= 1:  # 只测试前2个批次
            break
    
    return dataset, train_loader, val_loader

if __name__ == "__main__":
    dataset, train_loader, val_loader = test_data_preprocessing()