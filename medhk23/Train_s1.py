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


# ================= 随机种子函数 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================= Dataset =================
class PatchFinetuneDataset(Dataset):
    def __init__(self, data_root, patch_size=(64, 64, 64)):
        self.data_root = Path(data_root)
        if not self.data_root.exists():
            print(f"\n[ERROR] 训练数据路径不存在: {self.data_root}")
            sys.exit(1)

        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))
        if len(self.img_files) == 0:
            print(f"\n[ERROR] 路径下没找到 .npy 文件: {self.data_root}")
            sys.exit(1)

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


# ================= Loss =================
def combined_loss(pred_logits, target):
    ce_loss = F.cross_entropy(pred_logits, target)
    probs = torch.softmax(pred_logits, dim=1)[:, 1]
    target_bool = (target == 1).float()
    inter = (probs * target_bool).sum()
    union = probs.sum() + target_bool.sum()
    dice = (2. * inter + 1e-6) / (union + 1e-6)
    return 0.5 * ce_loss + 0.5 * (1 - dice)


def train_seed(args, seed):
    set_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 50}\n🚀 正在训练 [{args.name}] | Seed: {seed}\n{'=' * 50}")

    save_dir = Path("runs/finetune/comparison_methods")
    save_dir.mkdir(parents=True, exist_ok=True)

    # 1. 实例化模型
    if args.model_type == 'UNet3D':
        model = UNet3D(n_classes=2)
    elif args.model_type == 'UNet3D_MTL':
        model = UNet3D_MTL(n_classes=2)
    else:
        raise ValueError("Unknown model type")

    # 2. 加载预训练权重
    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        print(f"正在加载 ASOCA 预训练权重: {args.pretrained_weights}")
        try:
            ckpt = torch.load(args.pretrained_weights, map_location="cpu", weights_only=False)
        except:
            ckpt = torch.load(args.pretrained_weights, map_location="cpu")

        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt

        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        elif hasattr(state, 'state_dict'):
            state = state.state_dict()

        model.load_state_dict(state, strict=False)
    else:
        print("警告: 未找到预训练权重，将从头开始训练。")

    model.to(device).train()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda')

    dataset = PatchFinetuneDataset(DATA_PATH, patch_size=PATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")
        for imgs, labs in pbar:
            imgs, labs = imgs.to(device), labs.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(imgs)
                if isinstance(output, tuple):
                    seg_logits = output[0]  # 取分割输出
                else:
                    seg_logits = output
                loss = combined_loss(seg_logits, labs)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})


    save_path = save_dir / f"ft_{args.name}_seed{seed}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"✅ [{args.name}] (Seed {seed}) 微调完成！已保存至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="UNet3D_MTL")
    parser.add_argument("--name", type=str, default="resdamts")
    parser.add_argument("--tta", action="store_true", default=False)
    parser.add_argument("--pretrained_weights", type=str,
                        default=r"runs\train\example_resdamt\weights\best.pt")
    args = parser.parse_args()


    for s in [36]:
        train_seed(args, s)