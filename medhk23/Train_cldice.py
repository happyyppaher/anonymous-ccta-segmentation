import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import sys
from tqdm import tqdm
from pathlib import Path
from torch.cuda.amp import autocast, GradScaler
import random
import argparse
from skimage.filters import frangi

# 引入模型
from models.common import UNet3D, UNet3D_MTL

# ================= 核心配置区域 =================
DATA_PATH = r"data\external_imagecas\train_ft"
BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
LR = 0.0001
EPOCHS = 40


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PatchFinetuneDataset(Dataset):
    def __init__(self, data_root, patch_size=(64, 64, 64)):
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            print(f"\n[ERROR] 训练数据路径不存在: {self.data_root}")
            sys.exit(1)
        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))
        self.patch_size = np.array(patch_size)

    def __len__(self):
        return len(self.img_files)

    def normalize_zscore(self, img):
        return (img - np.mean(img)) / (np.std(img) + 1e-8)

    def get_random_crop(self, img, lab, vesselness):
        d, h, w = img.shape
        pd, ph, pw = self.patch_size
        fg_indices = np.argwhere(lab > 0)
        if len(fg_indices) > 0 and random.random() < 0.6:
            center = fg_indices[random.randint(0, len(fg_indices) - 1)]
            z, y, x = center
            z1 = max(0, min(z - pd // 2, d - pd))
            y1 = max(0, min(y - ph // 2, h - ph))
            x1 = max(0, min(x - pw // 2, w - pw))
        else:
            z1 = random.randint(0, max(0, d - pd))
            y1 = random.randint(0, max(0, h - ph))
            x1 = random.randint(0, max(0, w - pw))
        img_crop = img[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        lab_crop = lab[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        vess_crop = vesselness[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        return img_crop, lab_crop, vess_crop

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        lab_path = self.data_root / img_path.name.replace("img_", "lab_")
        img = np.load(img_path)
        lab = np.load(lab_path)
        if img.ndim == 4: img = img[0]
        if img.max() <= 1.0 + 1e-5: img = img * 1000.0
        img = self.normalize_zscore(img)
        try:
            vesselness = frangi(img, sigmas=range(1, 3), black_ridges=False)
            vesselness = (vesselness - vesselness.min()) / (vesselness.max() - vesselness.min() + 1e-8)
        except:
            vesselness = np.zeros_like(img)

        img_crop, lab_crop, vess_crop = self.get_random_crop(img, lab, vesselness)
        img_tensor = torch.from_numpy(img_crop).float().unsqueeze(0)
        vess_tensor = torch.from_numpy(vess_crop).float().unsqueeze(0)
        input_tensor = torch.cat([img_tensor, vess_tensor], dim=0)
        lab_tensor = torch.from_numpy(lab_crop).long()
        return input_tensor, lab_tensor


# =================3D Soft-clDice 损失函数模块 =================
def soft_erode(img):
    p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
    p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
    p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def soft_dilate(img):
    return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img, iters=5):  # 为加快速度，微调时迭代 5 次即可
    skel = torch.zeros_like(img)
    for _ in range(iters):
        eroded = soft_erode(img)
        opened = soft_open(eroded)
        skel = skel + F.relu(img - opened)
        img = eroded
    return torch.clamp(skel, 0, 1)


def cldice_combined_loss(pred_logits, target):
    # 1. 基础 CE + Dice
    ce_loss = F.cross_entropy(pred_logits, target)
    probs = torch.softmax(pred_logits, dim=1)[:, 1]  # [B, D, H, W]
    target_bool = (target == 1).float()
    inter = (probs * target_bool).sum()
    union = probs.sum() + target_bool.sum()
    dice = (2. * inter + 1e-6) / (union + 1e-6)

    # 2. 计算 Soft-clDice
    skel_pred = soft_skeletonize(probs.unsqueeze(1))
    skel_target = soft_skeletonize(target_bool.unsqueeze(1))

    tprec = (skel_pred * target_bool.unsqueeze(1)).sum() / (skel_pred.sum() + 1e-8)
    tsens = (skel_target * probs.unsqueeze(1)).sum() / (skel_target.sum() + 1e-8)
    cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-8)


    return 0.5 * ce_loss + 0.5 * (1 - dice) + 0.5 * (1 - cl_dice)


# =======================================================================


def main(args):
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save_dir = Path("runs/finetune/comparison_methods")
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"初始化模型: {args.model_type}...")
    model = UNet3D(n_classes=2) if args.model_type == 'UNet3D' else UNet3D_MTL(n_classes=2)

    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        print(f"加载预训练权重: {args.pretrained_weights}")
        ckpt = torch.load(args.pretrained_weights, map_location="cpu", weights_only=False)
        if isinstance(ckpt, torch.nn.Module):
            state = ckpt.state_dict()
        elif isinstance(ckpt, dict):
            state = ckpt.get('state_dict', ckpt.get('model', ckpt))
        else:
            state = ckpt
        model.load_state_dict(state, strict=False)

    model.to(device).train()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler()
    dataset = PatchFinetuneDataset(DATA_PATH, patch_size=PATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    print(f"开始微调 [{args.name}] (Seed: {args.seed})... (共 {EPOCHS} 轮)")
    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for imgs, labs in pbar:
            imgs, labs = imgs.to(device), labs.to(device)
            optimizer.zero_grad()
            with autocast():
                output = model(imgs)
                seg_logits = output[0] if isinstance(output, tuple) else output

                loss = cldice_combined_loss(seg_logits, labs)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    save_path = save_dir / f"ft_{args.name}_seed{args.seed}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"\n[{args.name}] 微调完成！权重已保存至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()


    args.seed = 36
    args.model_type = "UNet3D"
    args.name = "cldice"

    args.pretrained_weights = r"runs\train\example_exp\weights\best.pt"

    main(args)