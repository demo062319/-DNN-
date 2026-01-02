#!/usr/bin/env python3
"""
加载训练好的模型并进行推理
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
import os
from typing import Tuple, List
import json

# 从lightweight_model.py导入模型类
from lightweight_model import LightweightSegmentationNet

def load_model(model_path: str, device: str = 'cpu') -> torch.nn.Module:
    """
    加载训练好的模型
    
    Args:
        model_path: 模型文件路径
        device: 运行设备 ('cpu' 或 'cuda')
    
    Returns:
        加载的模型
    """
    # 尝试从检查点获取输入尺寸，否则使用默认值
    try:
        checkpoint = torch.load(model_path, map_location=device)
        config = checkpoint.get('config', {})
        input_size = config.get('model_config', {}).get('input_size', (256, 256))
        num_classes = config.get('model_config', {}).get('num_classes', 4)
    except:
        input_size = (256, 256)
        num_classes = 4
    
    # 初始化模型
    model = LightweightSegmentationNet(num_classes=num_classes, input_size=input_size)
    
    # 加载状态字典
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model

def preprocess_image(image_path: str, target_size: Tuple[int, int] = (128, 128)) -> torch.Tensor:
    """
    预处理图像
    
    Args:
        image_path: 图像文件路径
        target_size: 目标尺寸 (高度, 宽度)
    
    Returns:
        处理后的图像张量
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 转换为RGB格式
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 调整大小
    image = cv2.resize(image, (target_size[1], target_size[0]))
    
    # 转换为张量并归一化
    image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    
    # 添加批次维度
    image = image.unsqueeze(0)
    
    return image

def predict(model, image_tensor: torch.Tensor, device: str = 'cpu') -> torch.Tensor:
    """
    使用模型进行预测
    
    Args:
        model: 加载的模型
        image_tensor: 输入图像张量
        device: 运行设备
    
    Returns:
        预测结果张量
    """
    image_tensor = image_tensor.to(device)
    
    with torch.no_grad():
        outputs = model(image_tensor)
        # 使用softmax获取概率
        probabilities = F.softmax(outputs, dim=1)
        # 获取预测类别
        predictions = torch.argmax(probabilities, dim=1)
    
    return predictions

def visualize_results(image_path: str, prediction: torch.Tensor, output_path: str):
    """
    可视化预测结果
    
    Args:
        image_path: 原始图像路径
        prediction: 预测结果张量
        output_path: 输出图像路径
    """
    # 读取原始图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    # 转换颜色格式
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # 调整图像大小
    h, w = image.shape[:2]
    prediction_np = prediction.squeeze().cpu().numpy()
    prediction_resized = cv2.resize(prediction_np, (w, h), interpolation=cv2.INTER_NEAREST)
    
    # 定义颜色映射 (RGB格式)
    class_colors = {
        0: [0, 0, 0],      # 黑色 - 背景
        1: [255, 0, 0],    # 红色 - 类别1
        2: [0, 255, 0],    # 绿色 - 类别2
        3: [0, 0, 255]     # 蓝色 - 类别3
    }
    
    # 创建彩色分割图
    segmentation_map = np.zeros((h, w, 3), dtype=np.uint8)
    for class_id, color in class_colors.items():
        segmentation_map[prediction_resized == class_id] = color
    
    # 将分割图叠加到原始图像上
    alpha = 0.5  # 透明度
    overlay = cv2.addWeighted(image, 1-alpha, segmentation_map, alpha, 0)
    
    # 保存结果
    cv2.imwrite(output_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    
    print(f"可视化结果已保存到: {output_path}")

def main():
    """主函数示例"""
    # 模型路径
    model_path = "checkpoints/best.pth"
    
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return
    
    # 设备选择
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载模型
    print("正在加载模型...")
    model = load_model(model_path, device)
    print("模型加载完成!")
    
    # 测试图像路径 - 使用存在的图像
    test_image = "Data/test_images/0000f269f.jpg"  # 示例图像路径
    
    # 检查测试图像是否存在
    if not os.path.exists(test_image):
        print(f"错误: 测试图像不存在: {test_image}")
        return
    
    # 预处理图像
    print("正在预处理图像...")
    image_tensor = preprocess_image(test_image, target_size=(128, 128))
    
    # 进行预测
    print("正在进行预测...")
    prediction = predict(model, image_tensor, device)
    
    # 保存预测结果
    output_path = "prediction_result.jpg"
    visualize_results(test_image, prediction, output_path)
    
    print("推理完成!")

if __name__ == "__main__":
    main()