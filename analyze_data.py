#!/usr/bin/env python3
import pandas as pd
import numpy as np
import os

def analyze_dataset():
    """分析数据集格式和内容"""
    print("=== 数据集分析 ===")
    
    # 读取数据
    df = pd.read_csv('Data/train.csv')
    print(f'总记录数: {len(df)}')
    print(f'唯一图像数: {df["ImageId"].nunique()}')
    print(f'类别分布:')
    print(df['ClassId'].value_counts().sort_index())
    print(f'\n样本示例:')
    print(df.head())
    
    # 分析图像文件
    image_dir = 'Data/test_images'
    if os.path.exists(image_dir):
        image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
        print(f'\n图像文件数量: {len(image_files)}')
        
        # 获取第一个图像的尺寸
        if image_files:
            sample_img_path = os.path.join(image_dir, image_files[0])
            try:
                from PIL import Image
                img = Image.open(sample_img_path)
                print(f'示例图像尺寸: {img.size}')
                print(f'示例图像模式: {img.mode}')
            except ImportError:
                print('PIL未安装，无法获取图像尺寸')
    
    return df

if __name__ == "__main__":
    df = analyze_dataset()