#!/usr/bin/env python3
"""
监控训练进度和指标变化
"""

import os
import time
import subprocess
import signal

def monitor_training():
    """监控训练进度"""
    # 训练脚本路径
    training_script = "f:\\python-F\\IMS-LLM\\training_script.py"
    
    # 启动训练脚本
    process = subprocess.Popen(
        ["python", training_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    print("训练已开始，正在监控进度...")
    
    # 监控输出
    last_epoch = -1
    in_validation = False
    
    for line in iter(process.stdout.readline, ''):
        if not line:
            break
        
        # 打印输出
        print(line.strip())
        
        # 检查是否进入验证阶段
        if "训练 Epoch" in line:
            # 提取epoch信息
            epoch_str = line.split("训练 Epoch")[1].split(":")[0].strip()
            try:
                current_epoch = int(epoch_str)
                if current_epoch > last_epoch:
                    print(f"\n====== 进入新的Epoch: {current_epoch} ======\n")
                    last_epoch = current_epoch
            except:
                pass
        
        # 检查是否进入验证阶段
        if "验证" in line and "Batch" not in line:
            in_validation = True
            print("\n====== 进入验证阶段 ======\n")
        
        # 检查是否完成验证
        if "验证IoU" in line:
            print(f"\n====== 验证结果: {line.strip()} ======\n")
        
        # 检查是否退出验证
        if "训练 Epoch" in line and in_validation:
            in_validation = False
            print("\n====== 验证完成，返回训练 ======\n")
    
    # 等待进程结束
    process.wait()
    print("训练已完成")

if __name__ == "__main__":
    try:
        monitor_training()
    except KeyboardInterrupt:
        print("\n训练监控已停止")