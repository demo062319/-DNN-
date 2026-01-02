#!/usr/bin/env python3
"""
检查训练脚本中的指标计算部分，确认修复是否正确应用
"""

import os
import sys

def check_metrics_implementation():
    """检查指标计算实现"""
    # 训练脚本路径
    training_script = "f:\\python-F\\IMS-LLM\\training_script.py"
    
    # 检查是否包含FixedMetricsCalculator
    try:
        # 尝试多种编码方式打开文件
        for encoding in ['utf-8', 'gbk', 'gb2312', 'latin-1']:
            try:
                with open(training_script, 'r', encoding=encoding) as f:
                    content = f.read()
                print(f"成功使用 {encoding} 编码读取文件")
                break
            except UnicodeDecodeError:
                continue
        else:
            print("无法读取文件，尝试了多种编码方式")
            return
        
        print("检查指标计算实现...")
        
        # 检查FixedMetricsCalculator是否存在
        if "class FixedMetricsCalculator" in content:
            print("✓ 已找到FixedMetricsCalculator类")
        else:
            print("✗ 未找到FixedMetricsCalculator类")
            return
        
        # 检查FixedMetricsCalculator的使用
        if "FixedMetricsCalculator.calculate_iou" in content:
            print("✓ 已找到FixedMetricsCalculator.calculate_iou的使用")
        else:
            print("✗ 未找到FixedMetricsCalculator.calculate_iou的使用")
        
        if "FixedMetricsCalculator.calculate_pixel_accuracy" in content:
            print("✓ 已找到FixedMetricsCalculator.calculate_pixel_accuracy的使用")
        else:
            print("✗ 未找到FixedMetricsCalculator.calculate_pixel_accuracy的使用")
        
        # 提取FixedMetricsCalculator类的实现
        import re
        
        # 提取FixedMetricsCalculator类的定义
        class_match = re.search(r'class FixedMetricsCalculator.*?(?=\n\n|\nclass|\Z)', content, re.DOTALL)
        if class_match:
            print("\nFixedMetricsCalculator类实现:")
            print("-" * 50)
            print(class_match.group(0))
            print("-" * 50)
        
        # 检查是否有已修复的IoU计算逻辑
        if "if union == 0:" in content and "iou = torch.tensor(0.0, device=target.device)" in content:
            print("\n✓ 已找到修复后的IoU计算逻辑")
        else:
            print("\n✗ 未找到修复后的IoU计算逻辑")
        
        print("\n修复检查完成。")
    
    except Exception as e:
        print(f"检查过程中出错: {e}")
        sys.exit(1)

if __name__ == "__main__":
    check_metrics_implementation()