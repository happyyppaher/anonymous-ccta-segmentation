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
import argparse
from skimage.filters import frangi

from models.common import UNet3D_MTL, UNet3D


# ================= 随机种子固定 =================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =================  Loss =================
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


# =================  TTA 提取不确定性 =================
transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]
inv_transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]


def get_stage1_output(model, inputs):
    preds_list = []
    with torch.no_grad():
        for t, inv_t in zip(transforms, inv_transforms):
            aug_img = t(inputs)
            out = model(aug_img)
            seg_logits = out[0] if isinstance(out, tuple) else out


            prob = torch.softmax(seg_logits, dim=1)[:, 1:2]

            prob_orig = inv_t(prob)
            preds_list.append(prob_orig)
    stack = torch.stack(preds_list, dim=0)
    return stack.mean(dim=0), stack.std(dim=0)


# ================= 数据集 =================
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


        lab = np.where(lab > 0, 1, 0)
        if img.max() <= 1.0 + 1e-5: img = img * 2000.0 - 1000.0
        img = np.clip(img, -200, 800)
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


# ================= 主循环 =================
def main(args):
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"\n{'=' * 50}\n级联训练 (Seed: {args.seed})\n{'=' * 50}")

    os.makedirs(args.save_dir, exist_ok=True)


    print(f"Loading Frozen Stage 1 from {args.weights_s1}...")
    model_s1 = UNet3D_MTL(n_classes=2).to(device)
    ckpt1 = torch.load(args.weights_s1, map_location="cpu", weights_only=False)
    state1 = ckpt1['state_dict'] if isinstance(ckpt1, dict) and 'state_dict' in ckpt1 else ckpt1
    if isinstance(state1, dict) and 'model' in state1: state1 = state1['model']
    model_s1.load_state_dict(state1, strict=False)
    model_s1.eval()
    for param in model_s1.parameters(): param.requires_grad = False


    print(f"Loading S2 Pretrained from {args.pretrained_s2}...")
    model_s2 = UNet3D(n_classes=2, in_channels=3).to(device)
    ckpt2 = torch.load(args.pretrained_s2, map_location="cpu", weights_only=False)
    state2 = ckpt2['state_dict'] if isinstance(ckpt2, dict) and 'state_dict' in ckpt2 else ckpt2
    if isinstance(state2, dict) and 'model' in state2: state2 = state2['model']
    model_s2.load_state_dict(state2, strict=False)
    model_s2.train()

    dataset = PatchFinetuneDataset(args.data_path, patch_size=(64, 64, 64))
    loader = DataLoader(dataset, batch_size=1, shuffle=True, pin_memory=True)
    optimizer = optim.AdamW(model_s2.parameters(), lr=1e-4)
    scaler = GradScaler()

    for epoch in range(args.epochs):
        pbar = tqdm(loader, desc=f"Ep {epoch + 1}/{args.epochs}")
        for input_s1, labs in pbar:
            input_s1, labs = input_s1.to(device), labs.to(device)
            optimizer.zero_grad()

            with autocast():

                prob1, uncert1 = get_stage1_output(model_s1, input_s1)

                img_ct = input_s1[:, 0:1, ...]
                input_s2 = torch.cat([img_ct, prob1, uncert1], dim=1)

                output_s2 = model_s2(input_s2)
                seg_logits = output_s2[0] if isinstance(output_s2, tuple) else output_s2

                loss = segmentation_loss(seg_logits, labs)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    save_path = os.path.join(args.save_dir, f"best_cascade_s2_seed{args.seed}.pt")
    torch.save(model_s2.state_dict(), save_path)
    print(f"\n权重已保存至: {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    args.seed = 36
    args.epochs = 40

    args.data_path = r"data\external_imagecas\train_ft"
    args.save_dir = r"runs\finetune\cascade_s2_tta"


    args.weights_s1 = r"weights_imagecas\best_resdamt.pt"

    args.pretrained_s2 = r"runs\refine_stage\best.pt"

    main(args)