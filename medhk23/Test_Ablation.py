import torch
import numpy as np
import nibabel as nib
import os
import pandas as pd
from pathlib import Path
import scipy.ndimage as ndimage
from skimage import morphology
from skimage.morphology import skeletonize
import warnings
from monai.metrics import compute_hausdorff_distance, compute_average_surface_distance

warnings.filterwarnings("ignore")

try:
    from models.common import UNet3D_MTL, UNet3D
except ImportError:
    pass

# =====================================================================
TEST_MODE = "baseline"  # 可选: "baseline", "mtl", "geometric", "attention"

DATA_ROOT = r"data\medhk23_cca\train"
WEIGHTS_DIR = r"weights\medhk23_cca"


# =====================================================================

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


def compute_dice(pred, target):
    inter = (pred * target).sum()
    union = pred.sum() + target.sum()
    return (2. * inter + 1e-7) / (union + 1e-7)


def compute_cldice(v_p, v_l):
    if v_p.sum() == 0 and v_l.sum() == 0: return 1.0
    if v_p.sum() == 0 or v_l.sum() == 0: return 0.0
    s_p, s_l = skeletonize(v_p > 0), skeletonize(v_l > 0)
    tprec = (s_p * v_l).sum() / (s_p.sum() + 1e-8)
    tsens = (s_l * v_p).sum() / (s_l.sum() + 1e-8)
    return 2 * tprec * tsens / (tprec + tsens + 1e-8)


def compute_distance_metrics(pred, target):
    p = torch.from_numpy(pred).unsqueeze(0).unsqueeze(0).float()
    t = torch.from_numpy(target).unsqueeze(0).unsqueeze(0).float()
    if p.sum() == 0 or t.sum() == 0: return np.nan, np.nan
    return compute_hausdorff_distance(p, t, percentile=95).item(), compute_average_surface_distance(p, t).item()


# 🌟 原汁原味的朴素滑窗推理，没有花里胡哨的误伤
def sliding_window_inference(model, inp, crop_size=(64, 128, 128)):
    N, C, D, H, W = inp.shape
    pd_sz, ph, pw = crop_size
    prob_map = torch.zeros((N, 1, D, H, W), device=inp.device)
    count_map = torch.zeros((N, 1, D, H, W), device=inp.device)
    sd, sh, sw = 32, 64, 64
    z_list = list(range(0, max(1, D - pd_sz + 1), sd)) + ([D - pd_sz] if D > pd_sz else [])
    y_list = list(range(0, max(1, H - ph + 1), sh)) + ([H - ph] if H > ph else [])
    x_list = list(range(0, max(1, W - pw + 1), sw)) + ([W - pw] if W > pw else [])

    with torch.no_grad():
        for z in set(z_list):
            for y in set(y_list):
                for x in set(x_list):
                    patch = inp[:, :, z:z + pd_sz, y:y + ph, x:x + pw]
                    out = model(patch)
                    logits = out[0] if isinstance(out, tuple) else out
                    prob = torch.softmax(logits, dim=1)[:, 1:2] if logits.shape[1] == 2 else torch.sigmoid(logits)
                    prob_map[:, :, z:z + pd_sz, y:y + ph, x:x + pw] += prob
                    count_map[:, :, z:z + pd_sz, y:y + ph, x:x + pw] += 1.0
    return prob_map / (count_map + 1e-8)


transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]
inv_transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]


def main():
    device = torch.device("cuda")
    all_seeds_metrics = {"Dice": [], "clDice": [], "HD95": [], "ASD": []}


    all_files = sorted([f.name for f in Path(DATA_ROOT).glob("images/*.nii.gz")])
    if len(all_files) == 0: return
    test_count = min(5, max(1, len(all_files) - 10))
    files = all_files[-test_count:]

    for seed in [36, 42, 123]:
        set_seed(seed)
        print(f"\n{'=' * 50}\n🚀 测试模式: {TEST_MODE.upper()} | Seed: {seed}\n{'=' * 50}")

        weight_path = os.path.join(WEIGHTS_DIR, f"best_{TEST_MODE}_seed{seed}.pt")
        if not os.path.exists(weight_path): continue

        m_class = UNet3D if TEST_MODE in ["baseline", "geometric"] else UNet3D_MTL
        in_c = 2
        model = m_class(n_classes=2, in_channels=in_c) if m_class == UNet3D else m_class(n_classes=2)

        ckpt = torch.load(weight_path, map_location='cpu', weights_only=False)
        state = ckpt.state_dict() if isinstance(ckpt, torch.nn.Module) else ckpt.get('state_dict',
                                                                                     ckpt.get('model', ckpt))
        model.load_state_dict(state, strict=False)
        model.to(device).eval()

        dice_list, cldice_list, hd95_list, asd_list = [], [], [], []

        for f_name in files:
            img = nib.load(Path(DATA_ROOT) / "images" / f_name).get_fdata().astype(np.float32)
            lab = nib.load(Path(DATA_ROOT) / "labels" / f_name).get_fdata().astype(np.uint8)
            if img.shape[0] == img.shape[1]: img = np.transpose(img, (2, 0, 1)); lab = np.transpose(lab, (2, 0, 1))
            zoom = [1, 512 / img.shape[1], 512 / img.shape[2]]
            if zoom[1] != 1: img = ndimage.zoom(img, zoom, order=1); lab = ndimage.zoom(lab, zoom, order=0)

            img_norm = np.clip(img, 0, 800) / 800.0
            dummy_mask = (img_norm > 0.4).astype(np.float32)

            img_t = torch.from_numpy(img_norm).float().unsqueeze(0).unsqueeze(0).to(device)
            mask_t = torch.from_numpy(dummy_mask).float().unsqueeze(0).unsqueeze(0).to(device)
            mtl_t = torch.cat([img_t, mask_t], dim=1)

            with torch.no_grad():

                if TEST_MODE in ["baseline", "geometric", "mtl", "attention"]:
                    prob = sliding_window_inference(model, mtl_t)
                elif "tta" in TEST_MODE:
                    preds = [inv_t(sliding_window_inference(model, t(mtl_t))) for t, inv_t in
                             zip(transforms, inv_transforms)]
                    prob = torch.stack(preds, dim=0).mean(dim=0)

            pred_np = (prob.cpu().numpy().squeeze() > 0.5).astype(np.uint8)
            pred_clean = np.zeros_like(pred_np)
            labeled, num = morphology.label(pred_np, return_num=True)
            if num > 0:
                sizes = [(labeled == i).sum() for i in range(1, num + 1)]
                valid = [(i + 1, s) for i, s in enumerate(sizes) if s > 150]
                valid.sort(key=lambda x: x[1], reverse=True)
                for idx, _ in valid[:5]:
                    pred_clean[labeled == idx] = 1

            d = compute_dice(pred_clean, lab)
            dice_list.append(d)
            hd95, asd = compute_distance_metrics(pred_clean, lab)
            if not np.isnan(hd95): hd95_list.append(hd95); asd_list.append(asd)
            cldice_list.append(compute_cldice(pred_clean, lab))

        m_dice, m_cldice = np.mean(dice_list), np.mean(cldice_list)
        m_hd95, m_asd = np.mean(hd95_list), np.mean(asd_list)
        print(f"Seed {seed} -> Dice: {m_dice:.4f} | clDice: {m_cldice:.4f} | HD95: {m_hd95:.4f}")

        all_seeds_metrics["Dice"].append(m_dice)
        all_seeds_metrics["clDice"].append(m_cldice)
        all_seeds_metrics["HD95"].append(m_hd95)
        all_seeds_metrics["ASD"].append(m_asd)

    print("\n" + "=" * 50)
    print(f"MedHK23 {TEST_MODE.upper()} FINAL RESULTS ")
    if len(all_seeds_metrics['Dice']) > 0:
        print(
            f"Mean Dice:   {np.mean(all_seeds_metrics['Dice']):.4f} ± {np.std(all_seeds_metrics['Dice'], ddof=1):.4f}")
        print(
            f"Mean clDice: {np.mean(all_seeds_metrics['clDice']):.4f} ± {np.std(all_seeds_metrics['clDice'], ddof=1):.4f}")
        print(
            f"Mean HD95:   {np.mean(all_seeds_metrics['HD95']):.4f} ± {np.std(all_seeds_metrics['HD95'], ddof=1):.4f}")
        print(f"Mean ASD:    {np.mean(all_seeds_metrics['ASD']):.4f} ± {np.std(all_seeds_metrics['ASD'], ddof=1):.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()