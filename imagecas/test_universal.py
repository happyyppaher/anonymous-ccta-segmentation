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


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def get_tta_transforms():
    transforms = [
        lambda x: x,
        lambda x: torch.flip(x, [4]),
        lambda x: torch.flip(x, [3]),
        lambda x: torch.flip(x, [2])
    ]
    inv_transforms = [
        lambda x: x,
        lambda x: torch.flip(x, [4]),
        lambda x: torch.flip(x, [3]),
        lambda x: torch.flip(x, [2])
    ]
    return transforms, inv_transforms


def predict_sliding_window(model, input_tensor, patch_size, stride, use_tta=False):
    model.eval()
    b, c, d, h, w = input_tensor.shape
    pd_sz, ph, pw = patch_size
    sd, sh, sw = stride
    prob_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)
    count_map = torch.zeros((b, 1, d, h, w)).to(input_tensor.device)

    transforms, inv_transforms = get_tta_transforms()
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

                    if use_tta:
                        weighted_prob_sum = torch.zeros_like(patch[:, 0:1])
                        weight_sum = torch.zeros_like(patch[:, 0:1])

                        for t, inv_t in zip(transforms, inv_transforms):
                            aug_patch = t(patch)
                            output = model(aug_patch)

                            if isinstance(output, tuple):
                                seg_logits, cls_logits = output
                                confidence = torch.softmax(cls_logits, dim=1)[:, 1].view(b, 1, 1, 1, 1)
                            else:
                                seg_logits = output
                                confidence = torch.ones((b, 1, 1, 1, 1), device=seg_logits.device)

                            patch_prob = torch.softmax(seg_logits, dim=1)[:, 1:2]
                            patch_prob_inv = inv_t(patch_prob)

                            weighted_prob_sum += patch_prob_inv * confidence
                            weight_sum += confidence

                        final_patch_prob = weighted_prob_sum / (weight_sum + 1e-8)
                        prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += final_patch_prob
                        count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0
                    else:
                        output = model(patch)
                        if isinstance(output, tuple):
                            seg_logits = output[0]
                        else:
                            seg_logits = output

                        patch_prob = torch.softmax(seg_logits, dim=1)[:, 1:2]
                        prob_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += patch_prob
                        count_map[:, :, z_start:z_end, y_start:y_end, x_start:x_end] += 1.0

    return prob_map / (count_map + 1e-8)


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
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


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
def main(args):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset = TestDataset(args.data_path)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)

    dice_list, cldice_list, hd95_list, asd_list = [], [], [], []

    print("\n" + "=" * 50)
    print(f"STARTING IMAGECAS TEST")
    print(f"Model: {args.model_type} | Ensemble: {args.ensemble} | TTA: {args.tta}")
    print("=" * 50 + "\n")

    if not args.ensemble:
        if args.model_type == 'UNet3D':
            model = UNet3D(n_classes=2)
        else:
            model = UNet3D_MTL(n_classes=2)

        ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)

        if isinstance(ckpt, torch.nn.Module):
            state = ckpt.state_dict()
        else:
            state = ckpt['state_dict'] if isinstance(ckpt, dict) and 'state_dict' in ckpt else ckpt
            if isinstance(state, dict) and 'model' in state: state = state['model']

        missing, unexpected = model.load_state_dict(state, strict=False)
        model.to(device).eval()

        for imgs, labs, name in tqdm(loader, desc="Testing"):
            imgs, labs = imgs.to(device), labs.to(device)
            prob = predict_sliding_window(model, imgs, PATCH_SIZE, STRIDE, use_tta=args.tta)
            pred = (prob > 0.5).long().squeeze()
            target = labs.squeeze()

            d = dice_coeff(pred, target).item()
            dice_list.append(d)

            hd95_val, asd_val = compute_distance_metrics(pred, target)
            if not np.isnan(hd95_val):
                hd95_list.append(hd95_val)
                asd_list.append(asd_val)

            preds_np = pred.cpu().numpy()
            labs_np = target.cpu().numpy()
            cldice_val = compute_cldice(preds_np, labs_np)
            cldice_list.append(cldice_val)

            tqdm.write(
                f"Case {name[0]} | Dice: {d:.4f} | clDice: {cldice_val:.4f} | HD95: {hd95_val:.4f} | ASD: {asd_val:.4f}")

    else:
        # ==========================================================
        # ==========================================================
        print(f"Running Ensemble: \nModel 1: {Path(args.weights).stem}\nModel 2: {Path(args.weights_aux).stem}")
        model1 = UNet3D(n_classes=2).to(device).eval()
        model2 = UNet3D_MTL(n_classes=2).to(device).eval()

        ckpt1 = torch.load(args.weights, map_location="cpu", weights_only=False)
        if isinstance(ckpt1, torch.nn.Module):
            state1 = ckpt1.state_dict()
        else:
            state1 = ckpt1['state_dict'] if isinstance(ckpt1, dict) and 'state_dict' in ckpt1 else ckpt1
            if isinstance(state1, dict) and 'model' in state1: state1 = state1['model']
        model1.load_state_dict(state1, strict=False)

        ckpt2 = torch.load(args.weights_aux, map_location="cpu", weights_only=False)
        if isinstance(ckpt2, torch.nn.Module):
            state2 = ckpt2.state_dict()
        else:
            state2 = ckpt2['state_dict'] if isinstance(ckpt2, dict) and 'state_dict' in ckpt2 else ckpt2
            if isinstance(state2, dict) and 'model' in state2: state2 = state2['model']
        model2.load_state_dict(state2, strict=False)

        for imgs, labs, name in tqdm(loader, desc="Testing (Ensemble)"):
            imgs, labs = imgs.to(device), labs.to(device)

            prob1 = predict_sliding_window(model1, imgs, PATCH_SIZE, STRIDE, use_tta=False)
            prob2 = predict_sliding_window(model2, imgs, PATCH_SIZE, STRIDE, use_tta=False)

            avg_prob = (prob1 + prob2) / 2.0
            pred = (avg_prob > 0.5).long().squeeze()
            target = labs.squeeze()

            d = dice_coeff(pred, target).item()
            dice_list.append(d)

            hd95_val, asd_val = compute_distance_metrics(pred, target)
            if not np.isnan(hd95_val):
                hd95_list.append(hd95_val)
                asd_list.append(asd_val)

            preds_np = pred.cpu().numpy()
            labs_np = target.cpu().numpy()
            cldice_val = compute_cldice(preds_np, labs_np)
            cldice_list.append(cldice_val)

            tqdm.write(
                f"Case {name[0]} | Dice: {d:.4f} | clDice: {cldice_val:.4f} | HD95: {hd95_val:.4f} | ASD: {asd_val:.4f}")

    print("\n" + "=" * 50)
    print("UNIVERSAL TEST RESULTS (ImageCAS Data)")
    print("-" * 50)
    print(f"Final Mean Dice:   {np.mean(dice_list):.4f}")
    print(f"Final Mean clDice: {np.mean(cldice_list):.4f}")
    print(f"Final Mean HD95:   {np.mean(hd95_list):.4f}")
    print(f"Final Mean ASD:    {np.mean(asd_list):.4f}")
    print("=" * 50 + "\n")

    csv_name = "imagecas_test_results_ensemble.csv"
    pd.DataFrame({
        "Dice": dice_list,
        "clDice": cldice_list,
        "HD95": hd95_list + [np.nan] * (len(dice_list) - len(hd95_list)),
        "ASD": asd_list + [np.nan] * (len(dice_list) - len(asd_list)),
    }).to_csv(csv_name, index=False)
    print(f"Detailed case results saved to {csv_name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args = parser.parse_args()

    # ======================================================================
    args.data_path = r"data\external_imagecas\test"

    args.ensemble = False
    args.model_type = "UNet3D_MTL"

    args.weights = r"runs\finetune\comparison_methods\resdamt.pt"
    args.weights_aux = ""

    args.tta = True
    # ======================================================================

    main(args)