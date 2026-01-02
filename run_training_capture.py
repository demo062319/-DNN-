#!/usr/bin/env python3
"""
直接运行训练脚本并捕获验证阶段的输出
"""

import subprocess
import time
import sys

def run_training():
    """运行训练并捕获输出"""
    # 训练脚本路径
    training_script = "f:\\python-F\\IMS-LLM\\training_script.py"
    
    # 启动训练脚本
    print("正在启动训练脚本...")
    process = subprocess.Popen(
        ["python", training_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    # 捕获输出并检测验证阶段
    lines_to_capture = []
    validation_started = False
    
    for line in iter(process.stdout.readline, ''):
        if not line:
            break
        
        # 保存所有输出
        lines_to_capture.append(line)
        
        # 检查是否进入验证阶段
        if "训练 Epoch" in line and not validation_started:
            validation_started = True
            print("\n====== 检测到新Epoch，进入捕获模式 ======\n")
        
        # 如果正在验证阶段，捕获并打印输出
        if validation_started:
            print(line.strip())
            
            # 检查是否完成验证阶段
            if "验证IoU" in line:
                print(f"\n====== 检测到验证IoU输出: {line.strip()} ======\n")
            
            # 检查是否退出验证阶段（检测到下一个训练批次）
            if "训练 Epoch" in line and validation_started and "验证" not in line:
                print("\n====== 检测到下一个训练批次，验证阶段结束 ======\n")
                validation_started = False
                
                # 输出已捕获的验证相关信息
                print("\n====== 验证阶段已捕获完毕 ======\n")
                
                # 检查是否已经捕获到验证IoU
                has_validation_iou = any("验证IoU" in l for l in lines_to_capture)
                if has_validation_iou:
                    print("验证阶段已结束，成功捕获到验证IoU指标。")
                    break
    
    # 等待进程结束
    process.wait()
    print("训练脚本已结束")

if __name__ == "__main__":
    run_training()