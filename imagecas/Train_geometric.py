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

from models.common import UNet3D, UNet3D_MTL

DATA_PATH = r"data\external_imagecas\train_ft"
BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
LR = 0.0001
EPOCHS = 40


def set_seed(seed=36):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =======================================================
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


class GeometricLoss(nn.Module):
    def __init__(self, kernel_size: int = 3, geom_weight: float = 3.0):
        super().__init__()
        self.kernel_size = kernel_size
        self.geom_weight = geom_weight

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        device = pred_logits.device
        target_float = target.float().unsqueeze(1).to(device)  # [B, 1, D, H, W]

        probs = torch.softmax(pred_logits, dim=1)
        pred_fg = probs[:, 1:2]  # [B, 1, D, H, W]

        bce = F.binary_cross_entropy_with_logits(pred_logits[:, 1] - pred_logits[:, 0], target.float(),
                                                 reduction='none')
        pt = torch.exp(-bce)
        focal_loss = ((1 - pt) ** 2.0 * bce).mean()

        inter = (pred_fg * target_float).sum()
        union = pred_fg.sum() + target_float.sum()
        dice_loss = 1 - (2. * inter + 1e-5) / (union + 1e-5)
        base_loss = 0.5 * focal_loss + 0.5 * dice_loss

        pad = self.kernel_size // 2
        dilation = F.max_pool3d(target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        erosion = -F.max_pool3d(-target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        boundary_map = dilation - erosion

        geom_penalty = (torch.abs(pred_fg - target_float) * boundary_map).mean()

        return base_loss + self.geom_weight * geom_penalty


def main(args):
    set_seed(args.seed)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save_dir = Path("runs/finetune/comparison_methods")
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"初始化模型: {args.model_type}...")
    if args.model_type == 'UNet3D':
        model = UNet3D(n_classes=2)
    elif args.model_type == 'UNet3D_MTL':
        model = UNet3D_MTL(n_classes=2)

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

    criterion = GeometricLoss(kernel_size=3, geom_weight=3.0)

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
                loss = criterion(seg_logits, labs)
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

    # ======================================================================
    # ======================================================================
    args.seed = 42
    args.model_type = "UNet3D"
    args.name = "geometric"

    args.pretrained_weights = r"runs\train\exp\weights\best.pt"

    main(args)