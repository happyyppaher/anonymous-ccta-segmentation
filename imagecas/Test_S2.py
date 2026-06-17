import torch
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
import warnings

warnings.filterwarnings("ignore")

# ================= 配置与种子 =================
PATCH_SIZE = (64, 64, 64)
STRIDE = (32, 32, 32)


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ================= 指标 =================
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


# ================= ImageCAS 数据集 =================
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
        if img.max() <= 1.0 + 1e-5: img = img * 2000.0 - 1000.0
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


# ================= 🌟 防爆显存的滑窗推理 =================
def sliding_window_inference(model, input_tensor, patch_size, stride, device):
    model.eval()
    b, c, d, h, w = input_tensor.shape
    pd_sz, ph, pw = patch_size
    sd, sh, sw = stride

    # 存在 CPU 避免爆显存
    prob_map = torch.zeros((b, 1, d, h, w), dtype=torch.float32, device='cpu')
    count_map = torch.zeros((b, 1, d, h, w), dtype=torch.float32, device='cpu')

    z_list = [z for z in range(0, d - pd_sz + 1, sd)]
    if d > pd_sz and z_list[-1] != d - pd_sz: z_list.append(d - pd_sz)
    if d <= pd_sz: z_list = [0]
    y_list = [y for y in range(0, h - ph + 1, sh)]
    if h > ph and y_list[-1] != h - ph: y_list.append(h - ph)
    x_list = [x for x in range(0, w - pw + 1, sw)]
    if w > pw and x_list[-1] != w - pw: x_list.append(w - pw)

    with torch.no_grad():
        with torch.amp.autocast('cuda'):
            for z in z_list:
                for y in y_list:
                    for x in x_list:
                        z_end = min(z + pd_sz, d);
                        z_start = z_end - pd_sz
                        y_end = min(y + ph, h);
                        y_start = y_end - ph
                        x_end = min(x + pw, w);
                        x_start = x_end - pw

                        patch = input_tensor[:, :, z_start:z_end, y_start:y_end, x_start:x_end].to(device)
                        output = model(patch)
                        seg_logits = output[0] if isinstance(output, tuple) else output

                        patch_prob = torch.softmax(seg_logits, dim=1)[:, 1:2]

                        prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += patch_prob.cpu().float()
                        count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0

    return prob_map / (count_map + 1e-8)


transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]
inv_transforms = [lambda x: x, lambda x: torch.flip(x, [4]), lambda x: torch.flip(x, [3]), lambda x: torch.flip(x, [2])]


# ================= 主循环 =================
def main(args):
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    print(f"\n{'=' * 50}\n=== 开始级联 S2 测试 (TTA版) (Seed: {args.seed}) ===\n{'=' * 50}")

    print(f"Loading Stage 1 from {args.weights_s1}...")
    model_s1 = UNet3D_MTL(n_classes=2)
    ckpt1 = torch.load(args.weights_s1, map_location="cpu", weights_only=False)
    state1 = ckpt1['state_dict'] if isinstance(ckpt1, dict) and 'state_dict' in ckpt1 else ckpt1
    if isinstance(state1, dict) and 'model' in state1: state1 = state1['model']
    model_s1.load_state_dict(state1, strict=False)
    model_s1.to(device).eval()

    print(f"Loading Stage 2 from {args.weights_s2}...")
    model_s2 = UNet3D(n_classes=2, in_channels=3)
    ckpt2 = torch.load(args.weights_s2, map_location="cpu", weights_only=False)
    state2 = ckpt2['state_dict'] if isinstance(ckpt2, dict) and 'state_dict' in ckpt2 else ckpt2
    if isinstance(state2, dict) and 'model' in state2: state2 = state2['model']
    model_s2.load_state_dict(state2, strict=False)
    model_s2.to(device).eval()

    dataset = TestDataset(args.data_path)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    dice_s2_list, cldice_s2_list, hd95_s2_list, asd_s2_list = [], [], [], []

    with torch.no_grad():
        for input_s1, labs, name in tqdm(loader, desc="Testing"):
            input_s1 = input_s1.to(device)
            labs = labs.to(device)
            labs_sq = labs.squeeze()

            # 🌟 核心突破：对全图执行 4 次 TTA 滑窗，合并提取标准差
            preds = [inv_t(sliding_window_inference(model_s1, t(input_s1), PATCH_SIZE, STRIDE, device)) for t, inv_t in
                     zip(transforms, inv_transforms)]
            preds_tensor = torch.stack(preds, dim=0)

            prob_s1 = preds_tensor.mean(dim=0).to(device)  # 送回 GPU 拼合
            uncert_s1 = preds_tensor.std(dim=0).to(device)

            img_ct = input_s1[:, 0:1, ...]
            input_s2 = torch.cat([img_ct, prob_s1, uncert_s1], dim=1)

            # S2 最终滑窗
            prob_s2 = sliding_window_inference(model_s2, input_s2, PATCH_SIZE, STRIDE, device).to(device)

            pred_s2 = (prob_s2 > 0.5).long().squeeze()
            d2 = dice_coeff(pred_s2, labs_sq).item()
            dice_s2_list.append(d2)

            hd95_s2, asd_s2 = compute_distance_metrics(pred_s2, labs_sq)
            if not np.isnan(hd95_s2):
                hd95_s2_list.append(hd95_s2)
                asd_s2_list.append(asd_s2)

            cldice_s2 = compute_cldice(pred_s2.cpu().numpy(), labs_sq.cpu().numpy())
            cldice_s2_list.append(cldice_s2)

            tqdm.write(f"Case {name[0]} | Dice: {d2:.4f} clDice: {cldice_s2:.4f} HD95: {hd95_s2:.4f} ASD: {asd_s2:.4f}")

    print("\n" + "=" * 50)
    print(f"IMAGECAS CASCADE S2 RESULTS (Seed: {args.seed})")
    print("-" * 50)
    print(f"Final Mean Dice:   {np.mean(dice_s2_list):.4f}")
    print(f"Final Mean clDice: {np.mean(cldice_s2_list):.4f}")
    print(f"Final Mean HD95:   {np.mean(hd95_s2_list):.4f}")
    print(f"Final Mean ASD:    {np.mean(asd_s2_list):.4f}")
    print("=" * 50 + "\n")

    csv_name = f"ImageCAS_Cascade_S2_TTA_seed{args.seed}.csv"
    pd.DataFrame({
        "ID": [f.stem for f in dataset.img_files],
        "Dice": dice_s2_list, "clDice": cldice_s2_list,
        "HD95": hd95_s2_list + [np.nan] * (len(dice_s2_list) - len(hd95_s2_list)),
        "ASD": asd_s2_list + [np.nan] * (len(dice_s2_list) - len(asd_s2_list))
    }).to_csv(csv_name, index=False)
    print(f"保存至 {csv_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    args.seed = 36
    args.data_path = r"data\external\test"

    args.weights_s1 = rf"weights\best{args.seed}.pt"
    args.weights_s2 = rf"runs\finetune\cascade\best{args.seed}.pt"

    main(args)