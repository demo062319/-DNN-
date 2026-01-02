import torch
import torch.nn.functional as F

class FixedMetricsCalculator:
    """修复后的指标计算器"""
    
    @staticmethod
    def calculate_iou(pred, target, num_classes=4, ignore_index=-1):
        """
        计算IoU (Intersection over Union)
        
        Args:
            pred: 预测张量 (B, H, W)
            target: 目标张量 (B, H, W)
            num_classes: 类别数量
            ignore_index: 需要忽略的索引
        """
        ious = []
        
        # 检查是否有有效像素
        valid_mask = (target != ignore_index)
        
        for cls in range(num_classes):
            # 找到目标类别cls的像素
            target_cls = (target == cls)
            # 找到预测类别cls的像素
            pred_cls = (pred == cls)
            
            # 排除忽略的像素
            target_cls = target_cls & valid_mask
            pred_cls = pred_cls & valid_mask
            
            # 计算交集和并集
            intersection = (pred_cls & target_cls).float().sum()
            union = (pred_cls | target_cls).float().sum()
            
            # 计算IoU，避免除零
            if union == 0:
                # 如果该类别在目标中不存在，则IoU应该为0而不是1
                target_count = target_cls.float().sum()
                iou = torch.tensor(0.0, device=target.device)
            else:
                iou = intersection / union
            
            ious.append(iou)
        
        return torch.tensor(ious)
    
    @staticmethod
    def calculate_pixel_accuracy(pred, target, ignore_index=-1):
        """计算像素准确率"""
        # 创建有效掩码
        valid_mask = (target != ignore_index)
        
        # 计算正确预测的像素数
        correct = (pred == target) & valid_mask
        total = valid_mask.float().sum()
        
        # 避免除零
        if total == 0:
            return torch.tensor(0.0, device=target.device)
        
        return correct.float().sum() / total