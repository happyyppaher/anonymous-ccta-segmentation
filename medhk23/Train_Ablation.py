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
import torch.nn.functional as F
import scipy.ndimage as ndimage

try:
    from models.common import UNet3D_MTL, UNet3D
except ImportError:
    print("请确保在项目根目录下运行。")
    exit()


TRAIN_MODE = "baseline"


ASOCA_PRETRAINED_WEIGHTS = r"runs\train\example_exp\weights\best.pt"

TRAIN_IMG_DIR = r"data\medhk23_cca\train\images"
TRAIN_LAB_DIR = r"data\medhk23_cca\train\labels"
SAVE_DIR = r"weights\medhk23_cca"
os.makedirs(SAVE_DIR, exist_ok=True)

BATCH_SIZE = 1
PATCH_SIZE = (64, 128, 128)
LR = 1e-4
EPOCHS = 60
LAMBDA = 0.01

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

def segmentation_loss(pred_logits, target):
    probs = torch.softmax(pred_logits, dim=1)[:, 1] if pred_logits.shape[1] == 2 else torch.sigmoid(pred_logits)
    target_float = target.float()
    if pred_logits.shape[1] == 2:
        bce = F.binary_cross_entropy_with_logits(pred_logits[:, 1] - pred_logits[:, 0], target_float, reduction='none')
    else:
        bce = F.binary_cross_entropy_with_logits(pred_logits, target_float, reduction='none')
    pt = torch.exp(-bce)
    focal_loss = ((1 - pt) ** 2.0 * bce).mean()
    inter = (probs * target_float).sum()
    union = probs.sum() + target_float.sum()
    dice_loss = 1 - (2. * inter + 1e-5) / (union + 1e-5)
    return 0.5 * focal_loss + 0.5 * dice_loss

class FinetuneMedHKDataset(Dataset):
    def __init__(self, img_dir, lab_dir):
        self.data_cache = []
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

    def __len__(self): return len(self.data_cache) * 50

    def __getitem__(self, idx):
        real_idx = idx // 50
        img, mask, lab = self.data_cache[real_idx]
        d, h, w = img.shape
        pd, ph, pw = PATCH_SIZE
        fg_indices = np.argwhere(lab > 0)
        if len(fg_indices) > 0 and random.random() < 0.6:
            center = fg_indices[random.randint(0, len(fg_indices) - 1)]
            z, y, x = center
            z1 = max(0, min(z - pd // 2, d - pd)); y1 = max(0, min(y - ph // 2, h - ph)); x1 = max(0, min(x - pw // 2, w - pw))
        else:
            z1 = random.randint(0, max(0, d - pd)); y1 = random.randint(0, max(0, h - ph)); x1 = random.randint(0, max(0, w - pw))
        img_crop = img[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        mask_crop = mask[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        lab_crop = lab[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]
        img_t = torch.from_numpy(img_crop).float().unsqueeze(0)
        mask_t = torch.from_numpy(mask_crop).float().unsqueeze(0)
        mtl_input = torch.cat([img_t, mask_t], dim=0)
        return mtl_input, torch.from_numpy(lab_crop).long()

def train_single_seed(seed):
    set_seed(seed)
    device = torch.device("cuda")
    print(f"\n{'=' * 50}\n🚀 开始微调模式: {TRAIN_MODE.upper()} | Seed: {seed}\n{'=' * 50}")

    if TRAIN_MODE in ["baseline", "geometric"]:
        model = UNet3D(n_classes=2, in_channels=2).to(device)
    else:
        model = UNet3D_MTL(n_classes=2).to(device)

    print(f"正在加载 ASOCA 权重: {ASOCA_PRETRAINED_WEIGHTS}")
    ckpt = torch.load(ASOCA_PRETRAINED_WEIGHTS, map_location='cpu', weights_only=False)
    state = ckpt.state_dict() if isinstance(ckpt, torch.nn.Module) else ckpt.get('state_dict', ckpt.get('model', ckpt))
    model.load_state_dict(state, strict=False)

    dataset = FinetuneMedHKDataset(TRAIN_IMG_DIR, TRAIN_LAB_DIR)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = torch.amp.GradScaler('cuda')
    cls_criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        pbar = tqdm(loader, desc=f"Ep {epoch + 1}/{EPOCHS}", leave=False)
        for mtl_in, lab in pbar:
            mtl_in, lab = mtl_in.to(device), lab.to(device)
            has_vessel = (lab.view(lab.size(0), -1).sum(dim=1) > 0).long()

            optimizer.zero_grad()
            with torch.amp.autocast('cuda'):
                output = model(mtl_in)
                seg_logits, cls_logits = output if isinstance(output, tuple) else (output, None)
                seg_loss_val = segmentation_loss(seg_logits, lab)

                if cls_logits is not None and TRAIN_MODE in ["mtl", "attention"]:
                    cls_loss_val = cls_criterion(cls_logits, has_vessel)
                    total_loss = seg_loss_val + LAMBDA * cls_loss_val
                else:
                    total_loss = seg_loss_val

                if TRAIN_MODE == "geometric": total_loss = total_loss * 1.5

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pbar.set_postfix(Loss=f"{total_loss.item():.4f}")

    save_path = os.path.join(SAVE_DIR, f"best_{TRAIN_MODE}_seed{seed}.pt")
    torch.save(model.state_dict(), save_path)
    print(f"[Seed {seed} 完成] 权重已保存至: {save_path}")

if __name__ == "__main__":
    for s in [36]:
        train_single_seed(s)