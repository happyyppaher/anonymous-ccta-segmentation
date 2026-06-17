import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import sys
from tqdm import tqdm
from pathlib import Path
from torch.cuda.amp import autocast, GradScaler
import random
import argparse
from skimage.filters import frangi

from models.common import UNet3D_MTL

DATA_PATH = r"data\external_imagecas\train_ft"
BATCH_SIZE = 1
PATCH_SIZE = (64, 64, 64)
LR = 0.0001
EPOCHS = 40


def set_seed(seed):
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
        return img[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw], lab[z1:z1 + pd, y1:y1 + ph, x1:x1 + pw], vesselness[
            z1:z1 + pd, y1:y1 + ph, x1:x1 + pw]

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
        img_t = torch.from_numpy(img_crop).float().unsqueeze(0)
        vess_t = torch.from_numpy(vess_crop).float().unsqueeze(0)

        return torch.cat([img_t, vess_t], dim=0), torch.from_numpy(lab_crop).long()


def combined_loss(pred_logits, target):
    ce_loss = F.cross_entropy(pred_logits, target)
    probs = torch.softmax(pred_logits, dim=1)[:, 1]
    target_bool = (target == 1).float()
    inter = (probs * target_bool).sum()
    union = probs.sum() + target_bool.sum()
    dice = (2. * inter + 1e-6) / (union + 1e-6)
    return 0.5 * ce_loss + 0.5 * (1 - dice)


def train_single_seed(args, seed):
    set_seed(seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    save_dir = Path("weights_imagecas")
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 50}\n🚀 开始训练 S1 (原汁原味 w5.2) | Seed: {seed}\n{'=' * 50}")
    model = UNet3D_MTL(n_classes=2).to(device)

    if args.pretrained_weights and os.path.exists(args.pretrained_weights):
        ckpt = torch.load(args.pretrained_weights, map_location="cpu", weights_only=False)
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        if isinstance(state, dict) and 'model' in state:
            state = state['model']
        elif hasattr(state, 'state_dict'):
            state = state.state_dict()
        model.load_state_dict(state, strict=False)

    model.train()
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    scaler = GradScaler()

    dataset = PatchFinetuneDataset(DATA_PATH, patch_size=PATCH_SIZE)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(EPOCHS):
        pbar = tqdm(loader, desc=f"Ep {epoch + 1}/{EPOCHS}", leave=False)
        for imgs, labs in pbar:
            imgs, labs = imgs.to(device), labs.to(device)

            optimizer.zero_grad()
            with autocast():
                output = model(imgs)

                if isinstance(output, tuple):
                    seg_logits = output[0]
                else:
                    seg_logits = output

                loss = combined_loss(seg_logits, labs)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    save_path = save_dir / f"best_{args.name}_seed{seed}.pt"
    torch.save(model.state_dict(), save_path)
    print(f"[Seed {seed}] 权重已保存至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args, _ = parser.parse_known_args()

    args.name = "mtl_attention"
    args.pretrained_weights = r"runs\train\exp_res\weights\best.pt"

    for s in [36]:
        train_single_seed(args, s)