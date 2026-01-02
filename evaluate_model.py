#!/usr/bin/env python3
"""
评估模型性能
"""

import os
import torch
import numpy as np
import json
from typing import Dict, List, Tuple
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from load_model import load_model, predict, preprocess_image
from data_preprocessing import SegmentationDataset, get_transforms

def calculate_metrics(predictions: np.ndarray, ground_truth: np.ndarray, num_classes: int = 4) -> Dict:
    """
    计算分类指标
    
    Args:
        predictions: 预测结果
        ground_truth: 真实标签
        num_classes: 类别数量
    
    Returns:
        指标字典
    """
    # 扁平化数组以便计算指标
    y_true = ground_truth.flatten()
    y_pred = predictions.flatten()
    
    # 计算指标
    accuracy = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    
    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    
    # 计算各类别的IoU
    iou_per_class = []
    for i in range(num_classes):
        if i in y_true:
            # 计算当前类别的交集和并集
            true_mask = (y_true == i)
            pred_mask = (y_pred == i)
            intersection = np.sum(true_mask & pred_mask)
            union = np.sum(true_mask | pred_mask)
            
            if union == 0:
                iou = 1.0 if np.sum(true_mask) == 0 else 0.0
            else:
                iou = intersection / union
        else:
            iou = 0.0 if i in y_pred else 1.0
        
        iou_per_class.append(iou)
    
    # 计算平均IoU
    mean_iou = np.mean(iou_per_class)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'iou_per_class': iou_per_class,
        'mean_iou': mean_iou,
        'confusion_matrix': cm.tolist()
    }

def evaluate_model(model_path: str, test_data: List[Tuple[str, np.ndarray]], device: str = 'cpu') -> Dict:
    """
    评估模型性能
    
    Args:
        model_path: 模型路径
        test_data: 测试数据列表 [(图像路径, 真实分割图), ...]
        device: 运行设备
    
    Returns:
        评估结果字典
    """
    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"错误: 模型文件不存在: {model_path}")
        return {}
    
    # 加载模型
    print("正在加载模型...")
    model = load_model(model_path, device)
    print("模型加载完成!")
    
    # 存储预测结果和真实结果
    all_predictions = []
    all_ground_truth = []
    
    # 对测试数据进行推理
    print(f"开始评估，共{len(test_data)}张图像...")
    for i, (image_path, ground_truth) in enumerate(test_data):
        if i % 100 == 0:
            print(f"处理进度: {i}/{len(test_data)}")
        
        try:
            # 预处理图像
            image_tensor = preprocess_image(image_path)
            
            # 预测
            prediction = predict(model, image_tensor, device)
            prediction_np = prediction.squeeze().cpu().numpy()
            
            # 调整尺寸以匹配真实标签
            if prediction_np.shape != ground_truth.shape:
                # 使用最近邻插值调整大小
                prediction_np = np.array([
                    np.round(np.interp(
                        np.linspace(0, ground_truth.shape[0]-1, ground_truth.shape[0]),
                        np.linspace(0, prediction_np.shape[0]-1, prediction_np.shape[0]),
                        row
                    )).astype(int)
                    for row in prediction_np
                ])
            
            all_predictions.append(prediction_np)
            all_ground_truth.append(ground_truth)
        
        except Exception as e:
            print(f"处理图像{image_path}时出错: {e}")
            # 跳过这个图像，继续处理下一个
            continue
    
    # 检查是否有有效的预测结果
    if len(all_predictions) == 0 or len(all_ground_truth) == 0:
        print("错误: 没有有效的预测结果")
        return {}
    
    # 合并所有预测结果
    all_predictions = np.concatenate([p.flatten() for p in all_predictions])
    all_ground_truth = np.concatenate([g.flatten() for g in all_ground_truth])
    
    # 计算指标
    metrics = calculate_metrics(all_predictions, all_ground_truth)
    
    return metrics

def main():
    """主函数示例"""
    # 模型路径
    model_path = "checkpoints/best.pth"
    
    # 设备选择
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 加载测试数据集
    test_dataset = SegmentationDataset(
        csv_file='Data/train.csv',
        image_dir='Data/test_images',
        transform=get_transforms('val'),
        target_size=(128, 128),
        mode='val'
    )
    
    # 创建测试数据加载器
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=4, shuffle=False, num_workers=0)
    
    # 将数据集转换为列表格式，只使用存在的图像 [(image_path, ground_truth_mask), ...]
    test_data = []
    
    # 获取一些存在的小测试样本
    for i in range(min(5, len(test_dataset))):
        image_id = test_dataset.image_ids[i]
        # 确保路径格式正确
        image_path = os.path.join(test_dataset.image_dir, image_id).replace('\\', '/')
        
        # 检查图像是否存在
        if not os.path.exists(image_path):
            print(f"跳过不存在的图像: {image_path}")
            continue
        
        # 获取真实掩码
        _, ground_truth = test_dataset[i]
        
        test_data.append((image_path, ground_truth.numpy()))
    
    # 如果没有找到图像，使用默认测试图像
    if len(test_data) == 0:
        print("使用默认测试图像进行评估...")
        test_image_path = os.path.join(test_dataset.image_dir, "0000f269f.jpg").replace('\\', '/')
        if os.path.exists(test_image_path):
            # 创建虚拟掩码
            _, ground_truth = test_dataset[0]
            test_data.append((test_image_path, ground_truth.numpy()))
        else:
            print("错误: 没有找到任何可用的测试图像")
            return
    
    print(f"使用 {len(test_data)} 张图像进行评估")
    
    # 评估模型
    metrics = evaluate_model(model_path, test_data, device)
    
    # 保存评估结果
    output_path = "evaluation_results.json"
    with open(output_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"评估结果已保存到: {output_path}")
    
    # 打印关键指标
    if not metrics:
        print("\n=== 模型评估结果 ===")
        print("无法计算指标：没有有效的预测结果")
    else:
        print(f"\n=== 模型评估结果 ===")
        print(f"准确率: {metrics['accuracy']:.4f}")
        print(f"精确率: {metrics['precision']:.4f}")
        print(f"召回率: {metrics['recall']:.4f}")
        print(f"F1分数: {metrics['f1']:.4f}")
        print(f"平均IoU: {metrics['mean_iou']:.4f}")
        
        print(f"\n各类别IoU:")
        for i, iou in enumerate(metrics['iou_per_class']):
            print(f"  类别 {i}: {iou:.4f}")

if __name__ == "__main__":
    main()