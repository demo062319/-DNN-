# 轻量级深度前馈神经网络图像分割项目

## 项目概述

本项目实现了一个轻量级深度前馈神经网络用于图像语义分割任务。该模型专门针对有限硬件资源环境进行了优化，可以在资源受限的条件下进行有效的图像分割。模型支持多种图像分割应用，包括医学影像分析、自动驾驶和场景理解等。

## 安装与环境配置

### 依赖环境

本项目需要以下Python包：

```bash
pip install -r requirements.txt
```

主要依赖包括：
- torch>=1.12.0
- numpy>=1.21.0
- pandas>=1.3.0
- opencv-python>=4.5.0
- scikit-learn>=1.0.0
- matplotlib>=3.5.0
- tqdm>=4.62.0
- torchvision==0.24.1

### 硬件要求

- 内存：32GB（推荐）
- 存储：200GB（推荐）
- GPU：支持50%资源使用率
- 训练时间：约6小时（可调整）

## 数据集结构

项目使用的数据集位于`Data/`目录下，包含以下内容：

```
Data/
├── train.csv          # 训练数据标签，包含图像ID和分割掩码的RLE编码
└── test_images/       # 测试图像文件夹
```

训练数据文件(`train.csv`)包含以下列：
- `image_id`: 图像唯一标识符
- `segmentation`: 使用RLE编码的分割掩码

## 模型架构

本项目实现的轻量级图像分割网络`LightweightSegmentationNet`具有以下特点：

1. **编码器-解码器结构**：
   - 编码器：多级卷积和池化操作提取特征
   - 解码器：上采样和转置卷积恢复图像尺寸

2. **轻量化设计**：
   - 参数数量较少，适合资源受限环境
   - 使用批归一化加速训练过程
   - ReLU激活函数提高计算效率

3. **跳跃连接**：
   - 将编码器低级特征直接连接到解码器对应层
   - 保持细节信息，提高分割精度

## 训练过程

### 数据预处理

项目提供了数据预处理脚本(`data_preprocessing.py`)，主要功能包括：

1. 加载和解析RLE编码的分割掩码
2. 数据增强（翻转、旋转、缩放等）
3. 将数据转换为PyTorch张量格式
4. 创建数据集和数据加载器

### 训练脚本

使用`training_script.py`进行模型训练，主要步骤：

```bash
python training_script.py
```

训练过程包括：
1. 数据加载和预处理
2. 模型初始化
3. 损失函数设置（交叉熵+Dice损失）
4. 优化器配置
5. 训练循环和验证
6. 模型保存（`checkpoints/`目录）

训练过程中的关键参数可在脚本中调整：
- 学习率
- 批次大小
- 训练轮数
- 数据增强参数

### 训练监控

项目提供`monitor_training.py`脚本，用于监控训练进度：

```bash
python monitor_training.py
```

该脚本显示训练和验证的损失和指标变化，帮助评估训练效果。

## 模型评估与推理

### 评估脚本

使用`evaluate_model.py`对训练好的模型进行评估：

```bash
python evaluate_model.py
```

评估指标包括：
- 像素准确率
- 类别IoU（交并比）
- Dice系数

### 加载模型

使用`load_model.py`加载训练好的模型：

```python
from load_model import load_model

model = load_model('checkpoints/best.pth', device='cuda')
```

### 批量推理

使用`batch_test.py`对多张图像进行推理：

```bash
python batch_test.py
```

推理结果将保存在`results/`目录中。

## 结果可视化

训练和评估结果可以通过以下方式查看：

1. **训练曲线**：
   - 使用`monitor_training.py`脚本查看损失和指标变化
   - 训练日志保存在控制台输出中

2. **分割结果**：
   - `results/`目录包含分割结果图像
   - 文件名格式：`seg_原始图像ID.jpg`

3. **评估指标**：
   - `evaluation_results.json`包含详细的评估结果
   - 包含每个类别的IoU、平均IoU和像素准确率

## 关键文件说明

- `lightweight_model.py`: 定义轻量级分割网络架构
- `data_preprocessing.py`: 数据预处理和增强
- `training_script.py`: 完整的训练流程
- `monitor_training.py`: 训练进度监控
- `load_model.py`: 模型加载功能
- `evaluate_model.py`: 模型评估
- `batch_test.py`: 批量推理
- `fix_metrics.py`: 修正后的指标计算函数
- `check_model.py`: 模型结构检查工具
- `requirements.txt`: 项目依赖

## 使用示例

### 训练新模型

```bash
# 确保数据在Data/目录中
# 运行训练脚本
python training_script.py
```

### 评估模型

```bash
# 加载最佳模型并进行评估
python evaluate_model.py
```

### 使用模型进行预测

```python
import torch
from load_model import load_model
from data_preprocessing import preprocess_image
from PIL import Image

# 加载模型
model = load_model('checkpoints/best.pth', device='cuda')

# 加载并预处理图像
image = Image.open('path/to/your/image.jpg')
input_tensor = preprocess_image(image).unsqueeze(0).to('cuda')

# 进行预测
with torch.no_grad():
    output = model(input_tensor)
    prediction = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

# 可视化预测结果
import matplotlib.pyplot as plt
plt.figure(figsize=(10, 5))
plt.subplot(1, 2, 1)
plt.imshow(image)
plt.title('原始图像')
plt.axis('off')
plt.subplot(1, 2, 1)
plt.imshow(prediction, cmap='viridis')
plt.title('分割预测')
plt.axis('off')
plt.show()
```

## 性能优化建议

1. **数据加载优化**：
   - 使用多进程数据加载
   - 预先缓存数据到内存
   - 使用较快的存储介质（如SSD）

2. **模型优化**：
   - 减少模型层数或通道数
   - 使用更高效的激活函数
   - 量化模型权重

3. **训练优化**：
   - 使用较小的输入分辨率
   - 减少数据增强操作
   - 适当调整批次大小

## 常见问题解决

1. **内存不足**：
   - 减少批次大小
   - 降低输入图像分辨率
   - 使用梯度累积

2. **训练速度慢**：
   - 确保使用GPU加速
   - 检查数据加载器配置
   - 优化数据增强策略

3. **分割结果不理想**：
   - 增加训练轮数
   - 调整损失函数权重
   - 检查数据质量

## 许可证

本项目使用MIT许可证。

## 联系方式

如有问题或建议，请通过以下方式联系：
- 邮箱：your-email@example.com
- 项目仓库：https://github.com/yourusername/lightweight-segmentation

---

感谢使用本项目！希望它能帮助您在资源受限的环境中实现高效的图像分割。