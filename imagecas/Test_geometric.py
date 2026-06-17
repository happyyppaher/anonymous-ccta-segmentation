import torch
import numpy as np
import argparse
from tqdm import tqdm
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from models.common import UNet3D, UNet3D_MTL
from skimage.filters import frangi

from monai.metrics import compute_hausdorff_distance, compute_average_surface_distance
from skimage.morphology import skeletonize

PATCH_SIZE = (64, 64, 64)
STRIDE = (32, 32, 32)


class TestDataset(Dataset):
    def __init__(self, data_root):
        self.data_root = Path(data_root)
        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))

    def __len__(self):
        return len(self.img_files)

    def normalize_zscore(self, img):
        return (img - np.mean(img)) / (np.std(img) + 1e-8)

    def __getitem__(self, idx):
        img_path = self.img_files[idx]
        lab_path = self.data_root / img_path.name.replace("img_", "lab_")
        img = np.load(img_path)
        lab = np.load(lab_path)

        lab = np.where(lab > 0, 1, 0)
        if img.ndim == 4: img = img[0]

        if img.max() <= 1.0 + 1e-5:
            img = img * 2000.0 - 1000.0
        img = np.clip(img, -200, 800)
        img = self.normalize_zscore(img)

        try:
            vesselness = frangi(img, sigmas=range(1, 3), black_ridges=False)
            vesselness = (vesselness - vesselness.min()) / (vesselness.max() - vesselness.min() + 1e-8)
        except:
            vesselness = np.zeros_like(img)

        img_tensor = torch.from_numpy(img).float().unsqueeze(0)
        vess_tensor = torch.from_numpy(vesselness).float().unsqueeze(0)
        input_tensor = torch.cat([img_tensor, vess_tensor], dim=0)
        lab_tensor = torch.from_numpy(lab).long()
        return input_tensor, lab_tensor, img_path.stem


def get_tta_transforms():
    transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]
    inv_transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]),
                      lambda x: torch.flip(x, [2])]
    return transforms, inv_transforms


def predict_sliding_window(model, input_tensor, patch_size, stride, use_tta=False):
    model.eval()
    b, c, d, h, w = input_tensor.shape
    pd_sz, ph, pw = patch_size
    sd, sh, sw = stride
    prob_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)
    count_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)
    transforms, inv_transforms = get_tta_transforms()
    z_list = [z for z in range(0, d - pd_sz + 1, sd)];
    y_list = [y for y in range(0, h - ph + 1, sh)];
    x_list = [x for x in range(0, w - pw + 1, sw)]
    if d > pd_sz and z_list[-1] != d - pd_sz: z_list.append(d - pd_sz)
    if h > ph and y_list[-1] != h - ph: y_list.append(h - ph)
    if w > pw and x_list[-1] != w - pw: x_list.append(w - pw)
    if d <= pd_sz: z_list = [0]

    with torch.no_grad():
        for z in z_list:
            for y in y_list:
                for x in x_list:
                    z_end = min(z + pd_sz, d);
                    z_start = z_end - pd_sz
                    y_end = min(y + ph, h);
                    y_start = y_end - ph
                    x_end = min(x + pw, w);
                    x_start = x_end - pw
                    patch = input_tensor[:, :, z_start:z_end, y_start:y_end, x_start:x_end]

                    if use_tta:
                        weighted_prob_sum = torch.zeros_like(patch[:, 0:1])
                        weight_sum = torch.zeros_like(patch[:, 0:1])
                        for t, inv_t in zip(transforms, inv_transforms):
                            aug_patch = t(patch)
                            output = model(aug_patch)
                            seg_logits = output[0] if isinstance(output, tuple) else output
                            confidence = torch.softmax(output[1], dim=1)[:, 1].view(b, 1, 1, 1, 1) if isinstance(output,
                                                                                                                 tuple) else torch.ones(
                                (b, 1, 1, 1, 1), device=seg_logits.device)
                            patch_prob_inv = inv_t(torch.softmax(seg_logits, dim=1)[:, 1:2])
                            weighted_prob_sum += patch_prob_inv * confidence
                            weight_sum += confidence
                        prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += weighted_prob_sum / (
                                weight_sum + 1e-8)
                    else:
                        output = model(patch)
                        seg_logits = output[0] if isinstance(output, tuple) else output
                        prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += torch.softmax(seg_logits, dim=1)[
                            :, 1:2]
                    count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0
    return prob_map / (count_map + 1e-8)


def dice_coeff(pred, target):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2 * inter + 1e-7) / (union + 1e-7)


def compute_cldice(v_p: np.ndarray, v_l: np.ndarray) -> float:
    if v_p.sum() == 0 and v_l.sum() == 0: return 1.0
    if v_p.sum() == 0 or v_l.sum() == 0: return 0.0
    s_p = skeletonize(v_p > 0)
    s_l = skeletonize(v_l > 0)
    tprec = (s_p * v_l).sum() / (s_p.sum() + 1e-8)
    tsens = (s_l * v_p).sum() / (s_l.sum() + 1e-8)
    return 2 * tprec * tsens / (tprec + tsens + 1e-8)


def compute_distance_metrics(pred: torch.Tensor, target: torch.Tensor):
    p = pred.unsqueeze(0).unsqueeze(0).float()
    t = target.unsqueeze(0).unsqueeze(0).float()
    if p.sum() == 0 or t.sum() == 0: return np.nan, np.nan
    hd95 = compute_hausdorff_distance(p, t, percentile=95).item()
    asd = compute_average_surface_distance(p, t).item()
    return hd95, asd


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = TestDataset(args.data_path)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    dice_list, cldice_list, hd95_list, asd_list = [], [], [], []

    print(f"\n[{args.name.upper()} - Seed {args.seed}] STARTING IMAGECAS TEST...")

    model = UNet3D(n_classes=2) if args.model_type == 'UNet3D' else UNet3D_MTL(n_classes=2)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
    if isinstance(state, dict) and 'model' in state: state = state['model']
    model.load_state_dict(state, strict=False)
    model.to(device).eval()

    for imgs, labs, name in tqdm(loader, desc="Testing"):
        imgs, labs = imgs.to(device), labs.to(device)
        prob = predict_sliding_window(model, imgs, PATCH_SIZE, STRIDE, use_tta=args.tta)
        pred = (prob > 0.5).long().squeeze()
        target = labs.squeeze()

        d = dice_coeff(pred, target).item()
        dice_list.append(d)
        hd95_val, asd_val = compute_distance_metrics(pred, target)
        if not np.isnan(hd95_val): hd95_list.append(hd95_val); asd_list.append(asd_val)
        cldice_val = compute_cldice(pred.cpu().numpy(), target.cpu().numpy())
        cldice_list.append(cldice_val)

    print(
        f"\nResults -> Dice: {np.mean(dice_list):.4f} | clDice: {np.mean(cldice_list):.4f} | HD95: {np.mean(hd95_list):.4f} | ASD: {np.mean(asd_list):.4f}")

    csv_name = f"imagecas_results_{args.name}_seed{args.seed}.csv"
    pd.DataFrame({
        "Dice": dice_list, "clDice": cldice_list,
        "HD95": hd95_list + [np.nan] * (len(dice_list) - len(hd95_list)),
        "ASD": asd_list + [np.nan] * (len(dice_list) - len(asd_list)),
    }).to_csv(csv_name, index=False)
    print(f"保存至 {csv_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # ======================================================================
    # ======================================================================
    args.data_path = r"data\external_imagecas\test"
    args.model_type = "UNet3D"
    args.tta = False

    args.name = "geometric"
    args.seed = 36

    args.weights = r"runs\finetune\comparison_methods\best.pt"

    main(args)