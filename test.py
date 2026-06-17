from utils.loaders import load_all
import argparse
import torch
from pathlib import Path
import torchmetrics
import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import random
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.gridspec as gridspec
import torch.nn.functional as F

# 引入所有模型，包括新的 MTL 模型
from models.common import Dummy, UNet, UNet3D, UNetBig, ConvNeXtUnet, UNet3D_MTL
from models.Rep_ViT import RepViTUnet, RepViTUnet3D

from utils import my_logger


# ------------------------------------------------------------
# 1. 工具：加载权重
# ------------------------------------------------------------

def load_checkpoint(weights_path: str, device: torch.device, model_name: str) -> torch.nn.Module:
    """
    加载模型权重。根据 model_name 实例化对应的架构。
    """
    print(f'loading pretrained weights from {weights_path}')

    # 加载权重文件
    ckpt = torch.load(
        weights_path,
        map_location="cpu",
        weights_only=False,
    )

    # 获取 state_dict
    state_dict = None
    if isinstance(ckpt, torch.nn.Module):
        state_dict = ckpt.state_dict()
    elif isinstance(ckpt, dict):
        if "model" in ckpt:
            state_dict = ckpt["model"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)}")

    # 根据传入的 model_name 实例化模型
    if model_name == 'Unet3D_MTL':
        model = UNet3D_MTL(n_classes=2)
    elif model_name == 'Unet3D':
        model = UNet3D(n_classes=2)
    elif model_name == 'Unet':
        model = UNet(n_classes=2)
    elif model_name == 'RepViT3D':
        model = RepViTUnet3D(n_classes=2)
    else:
        # 默认回退到 UNet3D
        print(f"Warning: Model name '{model_name}' not explicitly handled, trying UNet3D...")
        model = UNet3D(n_classes=2)

    # 加载参数
    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as e:
        print(f"Strict loading failed, trying strict=False. Error: {e}")
        model.load_state_dict(state_dict, strict=False)

    model.to(device)
    model.eval()
    return model


# ------------------------------------------------------------
# 2. metric & 可视化工具
# ------------------------------------------------------------

def dice(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    # pred, target: [B, D, H, W]，二值
    inter = (pred * target).sum(dim=(1, 2, 3))
    union = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (2 * inter + eps) / (union + eps)


def postprocess(logits: torch.Tensor) -> torch.Tensor:
    # logits: [B, C, D, H, W]
    probs = torch.softmax(logits, dim=1)[:, 1]  # [B, D, H, W]
    return (probs > 0.5).long()


def compute_all_metrics(pred: torch.Tensor, target: torch.Tensor, num_classes: int = 2):
    device = pred.device
    tm_acc = torchmetrics.classification.MulticlassAccuracy(num_classes=num_classes, average="macro").to(device)
    tm_prec = torchmetrics.classification.MulticlassPrecision(num_classes=num_classes, average="macro").to(device)
    tm_rec = torchmetrics.classification.MulticlassRecall(num_classes=num_classes, average="macro").to(device)
    tm_dice = torchmetrics.classification.Dice(num_classes=num_classes, average="macro").to(device)

    p = pred.view(pred.size(0), -1)
    t = target.view(target.size(0), -1)

    return tm_acc(p, t).item(), tm_prec(p, t).item(), tm_rec(p, t).item(), tm_dice(p, t).item()


def save_boxplot(dice_array: np.ndarray, save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.boxplot(dice_array, vert=True)
    mean = np.mean(dice_array)
    median = np.median(dice_array)
    text = f"Mean: {mean:.4f}\nMedian: {median:.4f}"
    ax.text(1.05, 0.95, text, transform=ax.transAxes, va='top')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def save_hist(dice_array: np.ndarray, save_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(dice_array, bins=50, color="blue", alpha=0.7)
    ax.axvline(np.mean(dice_array), color="red", linestyle="--", label="Mean")
    ax.legend()
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


# ------------------------------------------------------------
# 3. 主逻辑
# ------------------------------------------------------------

def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"used device: {device}")

    weights_path = Path(args.weights)
    if not weights_path.exists():
        print(f"Error: Weights file not found at {weights_path}")
        return

    # 1) 加载模型
    model = load_checkpoint(str(weights_path), device, args.model)

    # 2) DataLoader
    data_path = Path(args.data_path)
    flag_3d = '3D' in args.model or '3d' in args.model or 'MTL' in args.model

    loaders = load_all(
        data_path,
        args.reshape_mode,
        args.crop_size,
        batch_size=1,
        scaler="standard",
        test_flag=True,
        flag_3D=flag_3d,
    )
    test_loader = loaders

    # 3) 推理
    dice_list = []
    all_acc, all_prec, all_rec, all_dice = [], [], [], []

    model.eval()
    print("Start testing...")
    with torch.no_grad():
        for i, (imgs, labs, cls_labs) in enumerate(test_loader):
            imgs = imgs.to(device)
            labs = labs.to(device).long()
            if labs.ndim == 5: labs = labs.squeeze(1)  # [B, 1, D, H, W] -> [B, D, H, W]

            # 处理 MTL 模型的双输出
            output = model(imgs)

            if isinstance(output, tuple):
                # (seg_logits, cls_logits)
                seg_logits = output[0]
            else:
                seg_logits = output

            preds = postprocess(seg_logits)

            # 计算 Dice
            batch_dice = dice(preds, labs)
            dice_list.append(batch_dice.cpu().numpy())

            # 计算其他指标
            acc, prec, rec, dsc = compute_all_metrics(preds, labs)
            all_acc.append(acc)
            all_prec.append(prec)
            all_rec.append(rec)
            all_dice.append(dsc)

    dice_array = np.concatenate(dice_list, axis=0)

    print("computing metrics...")
    print(f"Mean Dice:   {dice_array.mean():.4f}")
    print(f"Median Dice: {np.median(dice_array):.4f}")
    print(f"Std Dice:    {dice_array.std():.4f}")

    # 4) 保存 (修改这里以使用 exp 名字)
    # ---------------------------------------------------------
    # 自动提取 exp 名字逻辑:
    # Expected path pattern: .../runs/train/experiment/weights/best.pt
    # weights_path.parent 是 'weights'
    # weights_path.parent.parent is the experiment folder
    try:
        if weights_path.parent.name == 'weights':
            folder_name = weights_path.parent.parent.name  # extract experiment folder name
        else:
            folder_name = weights_path.stem + f"_{args.crop_size}_crop"  # 备用方案
    except:
        folder_name = weights_path.stem + f"_{args.crop_size}_crop"

    save_dir = Path("runs") / "test" / folder_name
    save_dir.mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------

    np.save(save_dir / "dice.npy", dice_array)
    pd.DataFrame({
        "acc": all_acc,
        "prec": all_prec,
        "rec": all_rec,
        "dice": all_dice,
    }).to_csv(save_dir / "test_metrics.csv", index=False)

    save_boxplot(dice_array, save_dir / "test_dice_boxplot.png", f"Test Dice ({folder_name})")
    save_hist(dice_array, save_dir / "test_dice_hist.png", f"Test Dice ({folder_name})")

    print(f"Results saved to {save_dir}")


def get_args():
    parser = argparse.ArgumentParser()


    parser.add_argument("--model", type=str, default="Unet3D", help="model name")


    parser.add_argument("--weights", type=str,
                        default=r"runs\train\example_exp\weights\best.pt",
                        help="path to .pt file")

    parser.add_argument("--data_path", type=str, default="dataset", help="path to dataset")
    parser.add_argument("--reshape_mode", type=str, default="crop", choices=["crop", "grid"])


    parser.add_argument("--crop_size", type=int, default=128)

    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = get_args()
    main(args)



