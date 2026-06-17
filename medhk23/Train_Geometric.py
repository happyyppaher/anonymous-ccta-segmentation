import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import nibabel as nib
from pathlib import Path
from tqdm import tqdm
import os
import random
import argparse
import torch.nn.functional as F
import scipy.ndimage as ndimage

try:
    from models.common import UNet3D
except ImportError:
    pass


# ================= 随机种子固定 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_hu(img):
    img_clip = np.clip(img, 0, 800)
    return img_clip / 800.0


# =================  Geometric Loss =================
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

        # 1. 基础 Focal + Dice
        bce = F.binary_cross_entropy_with_logits(pred_logits[:, 1] - pred_logits[:, 0], target.float(),
                                                 reduction='none')
        pt = torch.exp(-bce)
        focal_loss = ((1 - pt) ** 2.0 * bce).mean()

        inter = (pred_fg * target_float).sum()
        union = pred_fg.sum() + target_float.sum()
        dice_loss = 1 - (2. * inter + 1e-5) / (union + 1e-5)
        base_loss = 0.5 * focal_loss + 0.5 * dice_loss

        # 2. 几何先验边界提取 (Kernel=3)
        pad = self.kernel_size // 2
        dilation = F.max_pool3d(target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        erosion = -F.max_pool3d(-target_float, kernel_size=self.kernel_size, stride=1, padding=pad)
        boundary_map = dilation - erosion

        # 3. 施加 3x 几何惩罚
        geom_penalty = (torch.abs(pred_fg - target_float) * boundary_map).mean()

        return base_loss + self.geom_weight * geom_penalty


# ================= 数据集 =================
class FinetuneMedHKDataset(Dataset):
    def __init__(self, img_dir, lab_dir, patch_size=(64, 128, 128)):
        self.data_cache = []
        self.patch_size = patch_size
        cases = sorted([f.name for f in Path(img_dir).glob("*.nii.gz")])[:15]

        print("Pre-loading MedHK23 data to memory...")
        for f in tqdm(cases):
            img_path, lab_path = Path(img_dir) / f, Path(lab_dir) / f
            img = nib.load(img_path).get_fdata().astype(np.float32)
            lab = nib.load(lab_path).get_fdata().astype(np.uint8)

            if img.shape[0] == img.shape[1]: img = np.transpose(img, (2, 0, 1))
            if lab.shape != img.shape: lab = np.transpose(lab, (2, 0, 1))

            zoom = [1, 512 / img.shape[1], 512 / img.shape[2]]
            if zoom[1] != 1:
                img = ndimage.zoom(img, zoom, order=1)
                lab = ndimage.zoom(lab, zoom, order=0)

            img_norm = normalize_hu(img)
            dummy_mask = (img_norm > 0.4).astype(np.float32)
            self.data_cache.append((img_norm, dummy_mask, lab))

    def __len__(self):
        return len(self.data_cache) * 50

    def __getitem__(self, idx):
        real_idx = idx // 50
        img, mask, lab = self.data_cache[real_idx]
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
        mask_crop = mask[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        lab_crop = lab[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]

        img_t = torch.from_numpy(img_crop).float().unsqueeze(0)
        mask_t = torch.from_numpy(mask_crop).float().unsqueeze(0)
        mtl_input = torch.cat([img_t, mask_t], dim=0)

        return mtl_input, torch.from_numpy(lab_crop).long()


def train_single_seed(args):
    set_seed(args.seed)
    device = torch.device("cuda")
    print(f"\n{'=' * 50}\n=== 开始 MedHK23 几何先验微调 (Seed: {args.seed}) ===\n{'=' * 50}")

    os.makedirs(args.save_dir, exist_ok=True)


    model = UNet3D(n_classes=2, in_channels=2).to(device)


    asoca_weight_path = args.pretrained_weights_template.format(seed=args.seed)
    print(f"正在加载权重: {asoca_weight_path}")

    if not os.path.exists(asoca_weight_path):
        raise FileNotFoundError(f"找不到权重: {asoca_weight_path}")

    ckpt = torch.load(asoca_weight_path, map_location='cpu', weights_only=False)
    state = ckpt.state_dict() if isinstance(ckpt, torch.nn.Module) else ckpt.get('state_dict', ckpt.get('model', ckpt))
    model.load_state_dict(state, strict=False)

    dataset = FinetuneMedHKDataset(args.img_dir, args.lab_dir)
    loader = DataLoader(dataset, batch_size=1, shuffle=True)
    optimizer = optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    criterion = GeometricLoss(kernel_size=3, geom_weight=3.0)

    for epoch in range(args.epochs):
        model.train()
        pbar = tqdm(loader, desc=f"Ep {epoch + 1}/{args.epochs}", leave=False)

        for mtl_in, lab in pbar:
            mtl_in, lab = mtl_in.to(device), lab.to(device)

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(mtl_in)
                seg_logits = output[0] if isinstance(output, tuple) else output
                loss = criterion(seg_logits, lab)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            pbar.set_postfix(Loss=f"{loss.item():.4f}")

    save_path = os.path.join(args.save_dir, f"best_geometric_seed{args.seed}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"\n权重已保存至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    args.img_dir = r"data\medhk23_cca\train\images"
    args.lab_dir = r"data\medhk23_cca\train\labels"
    args.save_dir = r"weights\medhk23_cca"
    args.epochs = 60


    args.pretrained_weights_template = r"runs\train\example\weights\best.pt"

    for seed in [123]:
        args.seed = seed
        train_single_seed(args)