#!/usr/bin/env python3
"""
批量处理图像并进行推理
"""

import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from typing import List, Tuple
import json
from load_model import load_model, predict, visualize_results

class ImageDataset(Dataset):
    """自定义图像数据集"""
    
    def __init__(self, image_paths: List[str], target_size: Tuple[int, int] = (128, 128)):
        self.image_paths = image_paths
        self.target_size = target_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            # 如果无法读取图像，返回全黑图像
            image = np.zeros((self.target_size[0], self.target_size[1], 3), dtype=np.uint8)
        else:
            # 转换为RGB格式
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            # 调整大小
            image = cv2.resize(image, (self.target_size[1], self.target_size[0]))
        
        # 转换为张量并归一化
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image_tensor, os.path.basename(image_path)

def batch_predict(model, image_paths: List[str], output_dir: str, device: str = 'cpu', target_size: Tuple[int, int] = (128, 128)) -> List[Tuple[str, np.ndarray]]:
    """
    批量预测图像
    
    Args:
        model: 加载的模型
        image_paths: 图像路径列表
        output_dir: 输出目录
        device: 运行设备
        target_size: 目标尺寸
    
    Returns:
        预测结果列表 [(文件名, 预测结果), ...]
    """
    # 创建数据集
    dataset = ImageDataset(image_paths, target_size)
    
    # 创建数据加载器
    batch_size = 4  # 批量大小
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 存储结果
    results = []
    
    # 批量推理
    print(f"开始批量推理，共{len(image_paths)}张图像...")
    for i, (batch_images, filenames) in enumerate(dataloader):
        print(f"处理批次 {i+1}/{len(dataloader)}...")
        
        # 将批次移动到设备
        batch_images = batch_images.to(device)
        
        # 预测
        with torch.no_grad():
            outputs = model(batch_images)
            predictions = torch.argmax(outputs, dim=1)
        
        # 保存结果和可视化
        for j in range(len(filenames)):
            filename = filenames[j]
            prediction = predictions[j].cpu().numpy()
            
            # 添加到结果列表
            results.append((filename, prediction))
            
            # 保存可视化结果
            image_path = next((p for p in image_paths if os.path.basename(p) == filename), None)
            if image_path and os.path.exists(image_path):
                output_path = os.path.join(output_dir, f"seg_{filename}")
                visualize_results(image_path, torch.from_numpy(prediction).unsqueeze(0), output_path)
    
    return results

def test_model(model_path: str, test_images_dir: str, output_dir: str, device: str = 'cpu'):
    """
    测试模型并保存结果
    
    Args:
        model_path: 模型路径
        test_images_dir: 测试图像目录
        output_dir: 输出目录
        device: 运行设备
    """
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    # 加载模型
    print("正在加载模型...")
    model = load_model(model_path, device)
    print("模型加载完成!")
    
    # 获取测试图像路径
    if not os.path.exists(test_images_dir):
        print(f"错误: 测试图像目录不存在: {test_images_dir}")
        return
    
    image_paths = [os.path.join(test_images_dir, f) for f in os.listdir(test_images_dir) 
                   if os.path.isfile(os.path.join(test_images_dir, f)) and f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_paths:
        print(f"错误: 在目录{test_images_dir}中未找到图像文件")
        return
    
    print(f"找到{len(image_paths)}张图像")
    
    # 批量预测
    results = batch_predict(model, image_paths, output_dir, device)
    
    # 保存预测结果
    results_path = os.path.join(output_dir, "prediction_results.json")
    with open(results_path, 'w') as f:
        # 将numpy数组转换为列表，以便JSON序列化
        json_results = [(filename, pred.tolist()) for filename, pred in results]
        json.dump(json_results, f)
    
    print(f"所有结果已保存到: {output_dir}")
    print(f"预测结果详情已保存到: {results_path}")

def main():
    """主函数示例"""
    # 模型路径
    model_path = "checkpoints/best.pth"
    
    # 测试图像目录
    test_images_dir = "Data/test_images"
    
    # 输出目录
    output_dir = "results"
    
    # 设备选择
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 测试模型
    test_model(model_path, test_images_dir, output_dir, device)

if __name__ == "__main__":
    main()