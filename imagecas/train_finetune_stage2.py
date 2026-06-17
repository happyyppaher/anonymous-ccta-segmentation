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

from models.common import UNet3D_MTL, UNet3D

BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
LR = 0.0001
EPOCHS = 60

DATA_PATH = r"data\external_imagecas\train_ft"
WEIGHTS_S1 = r"runs\finetune\imagecas\f.pt"
WEIGHTS_S2_INIT = r"runs/refine/epoch.pt"


# ===========================================

class PatchFinetuneDataset(Dataset):
    def __init__(self, data_root, patch_size=(64, 64, 64)):
        self.data_root = Path(data_root)
        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))
        self.patch_size = np.array(patch_size)
        print(f"Found {len(self.img_files)} samples for Stage 2 Training.")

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
        if len(fg_indices) > 0 and random.random() < 0.7:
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


def combined_loss(pred_logits, target):
    ce_loss = F.cross_entropy(pred_logits, target)
    probs = torch.softmax(pred_logits, dim=1)[:, 1]
    target_bool = (target == 1).float()
    inter = (probs * target_bool).sum()
    union = probs.sum() + target_bool.sum()
    dice = (2. * inter + 1e-6) / (union + 1e-6)
    return 0.5 * ce_loss + 0.5 * (1 - dice)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    save_dir = Path("runs/finetune/imagecastage2")
    save_dir.mkdir(parents=True, exist_ok=True)

    dataset = PatchFinetuneDataset(DATA_PATH, patch_size=PATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)

    print(f"Loading Frozen Stage 1 from {WEIGHTS_S1}...")
    model_s1 = UNet3D_MTL(n_classes=2)
    ckpt1 = torch.load(WEIGHTS_S1, map_location="cpu", weights_only=False)
    state1 = ckpt1['state_dict'] if isinstance(ckpt1, dict) and 'state_dict' in ckpt1 else ckpt1
    if isinstance(state1, dict) and 'model' in state1: state1 = state1['model']
    model_s1.load_state_dict(state1, strict=False)
    model_s1.to(device)
    model_s1.eval()
    for param in model_s1.parameters():
        param.requires_grad = False

    print(f"Loading Trainable Stage 2 from {WEIGHTS_S2_INIT}...")
    model_s2 = UNet3D(n_classes=2, in_channels=3)
    ckpt2 = torch.load(WEIGHTS_S2_INIT, map_location="cpu", weights_only=False)
    state2 = ckpt2['state_dict'] if isinstance(ckpt2, dict) and 'state_dict' in ckpt2 else ckpt2
    if isinstance(state2, dict) and 'model' in state2: state2 = state2['model']
    model_s2.load_state_dict(state2, strict=False)
    model_s2.to(device).train()

    optimizer = optim.AdamW(model_s2.parameters(), lr=LR)
    scaler = GradScaler()

    print(f"Start Stage 2 Finetuning for {EPOCHS} epochs...")

    for epoch in range(EPOCHS):
        epoch_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch + 1}/{EPOCHS}")

        for input_s1, labs in pbar:
            input_s1, labs = input_s1.to(device), labs.to(device)

            optimizer.zero_grad()

            with autocast():
                with torch.no_grad():
                    output_s1 = model_s1(input_s1)
                    if isinstance(output_s1, tuple):
                        seg_logits = output_s1[0]
                    else:
                        seg_logits = output_s1

                    prob_s1 = torch.softmax(seg_logits, dim=1)[:, 1:2, ...]
                    uncert_s1 = - prob_s1 * torch.log(prob_s1 + 1e-8)

                    img_ct = input_s1[:, 0:1, ...]
                    input_s2 = torch.cat([img_ct, prob_s1, uncert_s1], dim=1)

                output_s2 = model_s2(input_s2)
                if isinstance(output_s2, tuple): output_s2 = output_s2[0]

                loss = combined_loss(output_s2, labs)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        if (epoch + 1) % 10 == 0:
            torch.save(model_s2.state_dict(), save_dir / f"ftepoch_{epoch + 1}.pt")

    print(f"Done! Stage 2 weights saved to {save_dir}")


if __name__ == "__main__":
    main()