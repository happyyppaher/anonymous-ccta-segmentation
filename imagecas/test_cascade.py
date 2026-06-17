import torch
import torch.nn.functional as F
import numpy as np
import argparse
from tqdm import tqdm
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from models.common import UNet3D_MTL, UNet3D
from skimage.filters import frangi

from monai.metrics import compute_hausdorff_distance, compute_average_surface_distance
from skimage.morphology import skeletonize

PATCH_SIZE = (64, 64, 64)
STRIDE = (32, 32, 32)


# ===========================================

class TestDataset(Dataset):
    def __init__(self, data_root):
        self.data_root = Path(data_root)
        self.img_files = sorted(list(self.data_root.glob("img_*.npy")))

    def __len__(self):
        return len(self.img_files)

    def normalize_zscore(self, img):
        mean = np.mean(img)
        std = np.std(img)
        return (img - mean) / (std + 1e-8)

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

        img_tensor = torch.from_numpy(img).float().unsqueeze(0)
        vess_tensor = torch.from_numpy(vesselness).float().unsqueeze(0)
        input_tensor = torch.cat([img_tensor, vess_tensor], dim=0)
        lab_tensor = torch.from_numpy(lab).long()

        return input_tensor, lab_tensor, img_path.stem


def predict_sliding_window(model, input_tensor, patch_size, stride, is_stage2=False):
    """
    通用滑窗预测：支持 Stage 1 和 Stage 2
    """
    model.eval()
    b, c, d, h, w = input_tensor.shape
    pd_sz, ph, pw = patch_size
    sd, sh, sw = stride

    prob_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)
    uncert_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device) if not is_stage2 else None
    count_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)

    z_list = [z for z in range(0, d - pd_sz + 1, sd)]
    if d > pd_sz and z_list[-1] != d - pd_sz: z_list.append(d - pd_sz)
    if d <= pd_sz: z_list = [0]

    y_list = [y for y in range(0, h - ph + 1, sh)]
    if h > ph and y_list[-1] != h - ph: y_list.append(h - ph)

    x_list = [x for x in range(0, w - pw + 1, sw)]
    if w > pw and x_list[-1] != w - pw: x_list.append(w - pw)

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
                    output = model(patch)

                    if not is_stage2:
                        if isinstance(output, tuple):
                            seg_logits = output[0]
                        else:
                            seg_logits = output

                        patch_prob = torch.softmax(seg_logits, dim=1)[:, 1:2, ...]
                        patch_uncert = - patch_prob * torch.log(patch_prob + 1e-8)

                        uncert_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += patch_uncert
                    else:
                        if isinstance(output, tuple): output = output[0]
                        patch_prob = torch.softmax(output, dim=1)[:, 1:2, ...]

                    prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += patch_prob
                    count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0

    final_prob = prob_map / (count_map + 1e-8)
    if not is_stage2:
        final_uncert = uncert_map / (count_map + 1e-8)
        return final_prob, final_uncert
    else:
        return final_prob, None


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
    if p.sum() == 0 or t.sum() == 0:
        return np.nan, np.nan
    hd95 = compute_hausdorff_distance(p, t, percentile=95).item()
    asd = compute_average_surface_distance(p, t).item()
    return hd95, asd


# ======================


def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"Loading Stage 1 (Fine-tuned) from {args.weights_s1}...")
    model_s1 = UNet3D_MTL(n_classes=2)
    ckpt1 = torch.load(args.weights_s1, map_location="cpu", weights_only=False)
    state1 = ckpt1['state_dict'] if isinstance(ckpt1, dict) and 'state_dict' in ckpt1 else ckpt1
    if isinstance(state1, dict) and 'model' in state1: state1 = state1['model']
    model_s1.load_state_dict(state1, strict=False)
    model_s1.to(device).eval()

    print(f"Loading Stage 2 (ASOCA Trained) from {args.weights_s2}...")
    model_s2 = UNet3D(n_classes=2, in_channels=3)
    try:
        ckpt2 = torch.load(args.weights_s2, map_location="cpu", weights_only=False)
    except:
        ckpt2 = torch.load(args.weights_s2, map_location="cpu")

    if isinstance(ckpt2, dict) and 'state_dict' in ckpt2:
        state2 = ckpt2['state_dict']
    elif isinstance(ckpt2, dict) and 'model' in ckpt2:
        state2 = ckpt2['model']
    else:
        state2 = ckpt2
    model_s2.load_state_dict(state2, strict=False)
    model_s2.to(device).eval()

    dataset = TestDataset(args.data_path)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    dice_s1_list, cldice_s1_list, hd95_s1_list, asd_s1_list = [], [], [], []
    dice_s2_list, cldice_s2_list, hd95_s2_list, asd_s2_list = [], [], [], []

    print(f"Start Comparison Inference on {len(dataset)} samples...")

    with torch.no_grad():
        for input_s1, labs, name in tqdm(loader, desc="Testing"):
            input_s1 = input_s1.to(device)  # [1, 2, D, H, W]
            labs = labs.to(device)
            labs_sq = labs.squeeze()

            prob_s1, uncert_s1 = predict_sliding_window(model_s1, input_s1, PATCH_SIZE, STRIDE, is_stage2=False)

            pred_s1 = (prob_s1 > 0.5).long().squeeze()
            d1 = dice_coeff(pred_s1, labs_sq).item()
            dice_s1_list.append(d1)

            hd95_s1, asd_s1 = compute_distance_metrics(pred_s1, labs_sq)
            if not np.isnan(hd95_s1):
                hd95_s1_list.append(hd95_s1)
                asd_s1_list.append(asd_s1)

            cldice_s1 = compute_cldice(pred_s1.cpu().numpy(), labs_sq.cpu().numpy())
            cldice_s1_list.append(cldice_s1)

            img_ct = input_s1[:, 0:1, ...]
            input_s2 = torch.cat([img_ct, prob_s1, uncert_s1], dim=1)

            prob_s2, _ = predict_sliding_window(model_s2, input_s2, PATCH_SIZE, STRIDE, is_stage2=True)

            pred_s2 = (prob_s2 > 0.5).long().squeeze()
            d2 = dice_coeff(pred_s2, labs_sq).item()
            dice_s2_list.append(d2)

            hd95_s2, asd_s2 = compute_distance_metrics(pred_s2, labs_sq)
            if not np.isnan(hd95_s2):
                hd95_s2_list.append(hd95_s2)
                asd_s2_list.append(asd_s2)

            cldice_s2 = compute_cldice(pred_s2.cpu().numpy(), labs_sq.cpu().numpy())
            cldice_s2_list.append(cldice_s2)

            tqdm.write(f"Case {name[0]} | "
                       f"S1 [Dice: {d1:.4f} clDice: {cldice_s1:.4f} HD95: {hd95_s1:.4f} ASD: {asd_s1:.4f}]  -->  "
                       f"S2 [Dice: {d2:.4f} clDice: {cldice_s2:.4f} HD95: {hd95_s2:.4f} ASD: {asd_s2:.4f}]")

    print("\n" + "=" * 80)
    print("FINAL EXTERNAL VALIDATION RESULTS (200-sample Exp)")
    print("-" * 80)
    print(
        f"Stage 1 (Res-DAMT) -> Mean Dice: {np.mean(dice_s1_list):.4f} | clDice: {np.mean(cldice_s1_list):.4f} | HD95: {np.mean(hd95_s1_list):.4f} | ASD: {np.mean(asd_s1_list):.4f}")
    print(
        f"Stage 2 (Cascade)  -> Mean Dice: {np.mean(dice_s2_list):.4f} | clDice: {np.mean(cldice_s2_list):.4f} | HD95: {np.mean(hd95_s2_list):.4f} | ASD: {np.mean(asd_s2_list):.4f}")
    print("-" * 80)
    print(
        f"Improvement        ->    Dice: {np.mean(dice_s2_list) - np.mean(dice_s1_list):+.4f} | clDice: {np.mean(cldice_s2_list) - np.mean(cldice_s1_list):+.4f} | HD95: {np.mean(hd95_s2_list) - np.mean(hd95_s1_list):+.4f} | ASD: {np.mean(asd_s2_list) - np.mean(asd_s1_list):+.4f}")
    print("=" * 80 + "\n")

    df = pd.DataFrame({
        "ID": [f.stem for f in dataset.img_files],
        "Dice_S1": dice_s1_list, "clDice_S1": cldice_s1_list,
        "HD95_S1": hd95_s1_list + [np.nan] * (len(dice_s1_list) - len(hd95_s1_list)),
        "ASD_S1": asd_s1_list + [np.nan] * (len(dice_s1_list) - len(asd_s1_list)),
        "Dice_S2": dice_s2_list, "clDice_S2": cldice_s2_list,
        "HD95_S2": hd95_s2_list + [np.nan] * (len(dice_s2_list) - len(hd95_s2_list)),
        "ASD_S2": asd_s2_list + [np.nan] * (len(dice_s2_list) - len(asd_s2_list))
    })
    df.to_csv("comparison_results_advanced.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights_s1", type=str,
                        default=r"runs\finetune\imagecas\best.pt")

    parser.add_argument("--weights_s2", type=str,
                        default=r"runs\finetune\stage2\best.pt")

    parser.add_argument("--data_path", type=str, default=r"data\external\test")

    args = parser.parse_args()
    main(args)