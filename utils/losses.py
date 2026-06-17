import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class SemanticLosses(nn.Module):
    """
    Focal + Dice 多类别分割损失 (支持 2D 和 3D 自适应)
    """

    def __init__(
            self,
            alpha: float = 1.0,
            gamma: float = 2.0,
            lambdas: Tuple[float, float] = (0.5, 0.5),
            weight: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()

        lam1, lam2 = lambdas
        s = lam1 + lam2
        self.lambda1 = lam1 / s
        self.lambda2 = lam2 / s

        self.alpha = alpha
        self.gamma = gamma
        self.class_weight = weight

        self.running_dict = {
            "loss": 0.0,
            "focal_loss": 0.0,
            "dice_loss": 0.0,
        }

    def _get_class_weight(self, device: torch.device) -> Optional[torch.Tensor]:
        if isinstance(self.class_weight, torch.Tensor):
            return self.class_weight.to(device)
        return None

    def forward(self, logits: torch.Tensor, target: torch.Tensor,
                spatial_weights: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Args:
            logits: [B, C, D, H, W] (3D) 或 [B, C, H, W] (2D)
            target: [B, D, H, W] (3D) 或 [B, H, W] (2D)
            spatial_weights: 对应形状的权重图 (可选)
        """
        device = logits.device
        target = target.long().to(device)

        # --- 1. Focal / Cross Entropy 部分 ---
        ce_loss = F.cross_entropy(logits, target, weight=self._get_class_weight(device), reduction='none')

        if spatial_weights is not None:
            ce_loss = ce_loss * spatial_weights

        ce_loss = ce_loss.mean()

        # --- 2. Dice Loss 部分 (只针对前景 Class 1) ---
        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1]  # [B, D, H, W] 或 [B, H, W]
        target_fg = (target == 1).float()

        numerator = 2 * (pred_fg * target_fg)
        denominator = pred_fg + target_fg

        if spatial_weights is not None:
            numerator = numerator * spatial_weights
            denominator = denominator * spatial_weights

        # Automatically infer summation dimensions.
        # 如果是 3D数据(rank 4: B,D,H,W)，求和维度是 (1,2,3)
        # 如果是 2D数据(rank 3: B,H,W)，求和维度是 (1,2)
        dims = tuple(range(1, pred_fg.ndim))

        dice_score = (numerator.sum(dim=dims) + 1e-6) / (denominator.sum(dim=dims) + 1e-6)
        dice_loss = 1 - dice_score.mean()

        # 汇总
        loss = self.lambda1 * ce_loss + self.lambda2 * dice_loss

        # 更新日志
        self.running_dict["loss"] += loss.item()
        self.running_dict["focal_loss"] += ce_loss.item()
        self.running_dict["dice_loss"] += dice_loss.item()

        return loss

    def get_current_values(self, n_batches: int = 1) -> dict:
        if n_batches == 1:
            return self.running_dict
        n = n_batches if n_batches > 0 else 1
        return {k: v / n for k, v in self.running_dict.items()}

    def reset(self) -> None:
        self.running_dict = {
            "loss": 0.0,
            "focal_loss": 0.0,
            "dice_loss": 0.0,
        }


class CELoss(nn.Module):
    def __init__(self, weights: Optional[torch.Tensor] = None) -> None:
        super().__init__()
        self.class_weight = weights
        self.running_dict = {"loss": 0.0}

    def _get_class_weight(self, device: torch.device) -> Optional[torch.Tensor]:
        if isinstance(self.class_weight, torch.Tensor):
            return self.class_weight.to(device)
        return None

    def forward(self, x: torch.Tensor, y: torch.Tensor, spatial_weights=None) -> torch.Tensor:
        device = x.device
        y = y.long().to(device)
        loss = F.cross_entropy(x, y, weight=self._get_class_weight(device), reduction='none')

        if spatial_weights is not None:
            loss = loss * spatial_weights

        loss = loss.mean()
        self.running_dict["loss"] += loss.item()
        return loss

    def get_current_values(self, n_batches: int = 1) -> dict:
        if n_batches == 1:
            return self.running_dict
        n = n_batches if n_batches > 0 else 1
        return {k: v / n for k, v in self.running_dict.items()}

    def reset(self) -> None:
        self.running_dict = {"loss": 0.0}


# Geometric loss implementation.

class GeometricLoss(nn.Module):
    """
    几何先验损失 (Geometric Loss)
    结合基础的 CrossEntropy + Dice，并对边界 (Boundary) 施加额外的几何约束惩罚
    对应实验配置: Kernel=3, Weight=3x
    """

    def __init__(self, kernel_size: int = 3, geom_weight: float = 3.0, lambdas: Tuple[float, float] = (0.5, 0.5)):
        super().__init__()
        self.kernel_size = kernel_size
        self.geom_weight = geom_weight
        self.lam1, self.lam2 = lambdas
        self.running_dict = {"loss": 0.0, "base_loss": 0.0, "geom_loss": 0.0}

    def forward(self, logits: torch.Tensor, target: torch.Tensor, spatial_weights=None) -> torch.Tensor:
        device = logits.device
        target_long = target.long().to(device)
        target_float = target.float().unsqueeze(1).to(device)  # [B, 1, D, H, W]

        probs = F.softmax(logits, dim=1)
        pred_fg = probs[:, 1:2]  # [B, 1, D, H, W]

        # 1. 基础 Loss (CE + Dice)
        ce_loss = F.cross_entropy(logits, target_long)
        inter = (pred_fg * target_float).sum()
        union = pred_fg.sum() + target_float.sum()
        dice_loss = 1 - (2. * inter + 1e-6) / (union + 1e-6)
        base_loss = self.lam1 * ce_loss + self.lam2 * dice_loss

        # 2. 几何先验 (提取形态学边界，Kernel=3)
        pad = self.kernel_size // 2
        # MaxPool 模拟膨胀，-MaxPool(-x) 模拟腐蚀，相减得到血管边界轮廓
        dilation = F.max_pool3d(target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        erosion = -F.max_pool3d(-target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        boundary_map = dilation - erosion

        # 3. 几何惩罚 (在边界区域犯错，给予 3 倍惩罚)
        geom_penalty = (torch.abs(pred_fg - target_float) * boundary_map).mean()

        # 总 Loss
        total_loss = base_loss + self.geom_weight * geom_penalty

        self.running_dict["loss"] += total_loss.item()
        self.running_dict["base_loss"] += base_loss.item()
        self.running_dict["geom_loss"] += geom_penalty.item()

        return total_loss

    def get_current_values(self, n_batches: int = 1) -> dict:
        n = n_batches if n_batches > 0 else 1
        return {k: v / n for k, v in self.running_dict.items()}

    def reset(self) -> None:
        self.running_dict = {"loss": 0.0, "base_loss": 0.0, "geom_loss": 0.0}










