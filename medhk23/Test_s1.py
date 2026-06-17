import torch
import numpy as np
import argparse
from tqdm import tqdm
import pandas as pd
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import os
import warnings

from models.common import UNet3D_MTL
from skimage.filters import frangi
from monai.metrics import compute_hausdorff_distance, compute_average_surface_distance
from skimage.morphology import skeletonize

warnings.filterwarnings("ignore")

# ================= 纯净参数 =================
PATCH_SIZE = (64, 64, 64)
STRIDE = (32, 32, 32)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


# ================= 数据集 =================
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

        # 严格遵守你 Baseline 的处理逻辑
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


# ================= 纯净滑窗 =================
def predict_sliding_window_pure(model, input_tensor, patch_size, stride):
    model.eval()
    b, c, d, h, w = input_tensor.shape
    pd_sz, ph, pw = patch_size
    sd, sh, sw = stride
    prob_map = torch.zeros((b, 1, d, h, w), device=input_tensor.device)
    count_map = torch.zeros((b, 1, d, h, w), device=input_tensor.device)

    z_list = [z for z in range(0, d - pd_sz + 1, sd)]
    y_list = [y for y in range(0, h - ph + 1, sh)]
    x_list = [x for x in range(0, w - pw + 1, sw)]
    if d > pd_sz and z_list[-1] != d - pd_sz: z_list.append(d - pd_sz)
    if h > ph and y_list[-1] != h - ph: y_list.append(h - ph)
    if w > pw and x_list[-1] != w - pw: x_list.append(w - pw)
    if d <= pd_sz: z_list = [0]

    with torch.no_grad():
        for z in z_list:
            for y in y_list:
                for x in x_list:
                    z_end = min(z + pd_sz, d)
                    z_start = z_end - pd_sz
                    y_end = min(y + ph, h)
                    y_start = y_end - ph
                    x_end = min(x + pw, w)
                    x_start = x_end - pw

                    patch = input_tensor[:, :, z_start:z_end, y_start:y_end, x_start:x_end]

                    with torch.amp.autocast('cuda'):
                        output = model(patch)
                        seg_logits = output[0] if isinstance(output, tuple) else output
                        prob = torch.softmax(seg_logits, dim=1)[:, 1:2]

                    prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += prob
                    count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0

    return prob_map / (count_map + 1e-8)


# ================= 指标计算 =================
def dice_coeff(pred, target):
    inter = (pred * target).sum().float()
    union = pred.sum().float() + target.sum().float()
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

    all_seeds_metrics = {"Dice": [], "clDice": [], "HD95": [], "ASD": []}

    print(f"\n{'=' * 50}\n \n{'=' * 50}")

    for seed in [36, 42, 123]:
        set_seed(seed)
        weight_path = os.path.join(args.weights_dir, f"best_{args.name}_seed{seed}.pt")

        if not os.path.exists(weight_path):
            print(f"跳过 Seed {seed}，找不到权重: {weight_path}")
            continue

        # S1 对应的是 UNet3D_MTL
        model = UNet3D_MTL(n_classes=2).to(device)
        ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
        state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
        if isinstance(state, dict) and 'model' in state: state = state['model']
        model.load_state_dict(state, strict=False)
        model.eval()

        dice_list, cldice_list, hd95_list, asd_list = [], [], [], []
        results = []

        for imgs, labs, name in tqdm(loader, desc=f"Testing Seed {seed}"):
            imgs, labs = imgs.to(device), labs.to(device)


            prob = predict_sliding_window_pure(model, imgs, PATCH_SIZE, STRIDE)


            pred = (prob > 0.5).long().squeeze()
            target = labs.squeeze()

            d = dice_coeff(pred, target).item()
            dice_list.append(d)

            hd95_val, asd_val = compute_distance_metrics(pred, target)
            if not np.isnan(hd95_val): hd95_list.append(hd95_val); asd_list.append(asd_val)

            cldice_val = compute_cldice(pred.cpu().numpy(), target.cpu().numpy())
            cldice_list.append(cldice_val)

            results.append({"Case": name[0], "Dice": d, "clDice": cldice_val, "HD95": hd95_val, "ASD": asd_val})

        m_dice, m_cldice = np.mean(dice_list), np.mean(cldice_list)
        m_hd95, m_asd = np.mean(hd95_list), np.mean(asd_list)
        print(f"Seed {seed} -> Dice: {m_dice:.4f} | clDice: {m_cldice:.4f} | HD95: {m_hd95:.4f} | ASD: {m_asd:.4f}")

        all_seeds_metrics["Dice"].append(m_dice)
        all_seeds_metrics["clDice"].append(m_cldice)
        all_seeds_metrics["HD95"].append(m_hd95)
        all_seeds_metrics["ASD"].append(m_asd)

        pd.DataFrame(results).to_csv(f"ImageCAS_{args.name}_seed{seed}.csv", index=False)

    print("\n" + "=" * 50)
    print(f"ImageCAS {args.name} FINAL RESULTS ")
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
    parser = argparse.ArgumentParser()
    args, _ = parser.parse_known_args()


    args.data_path = r"data\external_imagecas\test"
    args.weights_dir = r"weights_imagecas"


    args.name = "Stage1"

    main(args)