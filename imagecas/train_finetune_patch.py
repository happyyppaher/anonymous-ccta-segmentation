import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
from tqdm import tqdm
from pathlib import Path
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import random
from skimage.filters import frangi

from models.common import UNet3D_MTL

BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
LR = 0.0001
EPOCHS = 80

LAMBDA = 0.01


# ===========================================

class PatchFinetuneDataset(Dataset):
    def __init__(self, data_root, patch_size=(64, 64, 64)):
        self.data_root = Path(data_root)
        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))
        self.patch_size = np.array(patch_size)
        print(f"Found {len(self.img_files)} samples for Patch Training.")

    def __len__(self):
        return len(self.img_files)

    def normalize_zscore(self, img):
        mean = np.mean(img)
        std = np.std(img)
        return (img - mean) / (std + 1e-8)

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


def segmentation_loss(pred_logits, target):
    """计算分割损失 (CE + Dice)"""
    ce_loss = F.cross_entropy(pred_logits, target)
    probs = torch.softmax(pred_logits, dim=1)[:, 1]
    target_bool = (target == 1).float()
    inter = (probs * target_bool).sum()
    union = probs.sum() + target_bool.sum()
    dice = (2. * inter + 1e-6) / (union + 1e-6)
    return 0.5 * ce_loss + 0.5 * (1 - dice)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    data_path = r"data\external_imagecas\train_ft"
    pretrained_weights = r"runs\train\exp14.1\weights\best_9.pt"

    save_dir = Path(r"runs\finetune\multitask_pure_lambda0.01")
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = PatchFinetuneDataset(data_path, patch_size=PATCH_SIZE)
    if len(dataset) == 0:
        print("Error: No training data found!")
        return
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

    print(f"Loading MultiTask weights from {pretrained_weights}...")
    model = UNet3D_MTL(n_classes=2)

    try:
        ckpt = torch.load(pretrained_weights, map_location="cpu", weights_only=False)
    except:
        ckpt = torch.load(pretrained_weights, map_location="cpu")

    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    elif hasattr(state, 'state_dict'):
        state = state.state_dict()
    model.load_state_dict(state, strict=False)

    model.to(device).train()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler()

    cls_criterion = nn.CrossEntropyLoss()

    print(f"Start Finetuning (MultiTask, lambda={LAMBDA}) for {EPOCHS} epochs...")

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for imgs, labs in pbar:
            imgs, labs = imgs.to(device), labs.to(device)

            # labs shape: [B, D, H, W]
            has_vessel = (labs.view(labs.size(0), -1).sum(dim=1) > 0).long()

            optimizer.zero_grad()
            with autocast():
                output = model(imgs)

                if isinstance(output, tuple):
                    seg_logits, cls_logits = output
                else:
                    seg_logits = output
                    cls_logits = None

                seg_loss_val = segmentation_loss(seg_logits, labs)

                if cls_logits is not None:
                    cls_loss_val = cls_criterion(cls_logits, has_vessel)
                    total_loss = seg_loss_val + LAMBDA * cls_loss_val
                else:
                    total_loss = seg_loss_val
                    cls_loss_val = torch.tensor(0.0)

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            pbar.set_postfix({
                "Loss": f"{total_loss.item():.4f}",
                "Seg": f"{seg_loss_val.item():.4f}",
                "Cls": f"{cls_loss_val.item():.4f}"
            })

        if (epoch + 1) == EPOCHS or (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), save_dir / f"best.pt")

    print(f"Done! Weights saved to {save_dir}")


if __name__ == "__main__":
    main()