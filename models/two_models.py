# -*- coding: utf-8 -*-
"""
Standalone training/testing script for two additional comparison models on ASOCA/CCTA data.

使用方法：
1) Copy this file to the project root directory or any working directory.
2) Modify DATA_ROOT in CONFIG to the dataset path.
3) Run this file from an IDE or command line.
4) 结果会保存在 OUTPUT_ROOT 下：每个 seed 的 per_case_metrics.csv、seed_summary.csv，最终 Table-I 格式在 final_table_rows.csv。

重要说明：
- 本代码默认使用你已经分好的固定 split：dataset/train, dataset/val, dataset/test。
- 每个 split 下会自动读取 Diseased 和 Normal 两类；它们不是分类标签，只是病例分组，分割训练时都会合并使用。
- 默认寻找 CTCA 图像目录和 mask/label/annotation 目录。若标签目录名字不同，请改 CONFIG["LABEL_DIR_CANDIDATES"]。
- 这是论文模型的可运行复现实验版：
  ZhangATPNetLite 对应 Zhang 2024 的 ADE/HTL/BAI 拓扑多任务思想的 voxel-space 简化复现；
  YangGBCNetLite 对应 Yang 2025 的 geometry-based cascaded coarse-to-fine 思想的 voxel-space 简化复现。
  若要官方 mesh-GCN 完全复现 Yang，需要额外 mesh annotation / GCN 流程。
"""

import os
import re
import csv
import math
import time
import random
import warnings
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np

warnings.filterwarnings("ignore")

# =========================
# 0. 你只需要改这里
# =========================
CONFIG = {
    # 数据集根目录：里面应该有 train / val / test
    "DATA_ROOT": r"dataset",

    # 输出目录
    "OUTPUT_ROOT": r"runs\added_two_models",

    # 跑哪些模型。第一次建议先只跑一个：("ZhangATPNetLite",) 或 ("YangGBCNetLite",)
    "MODELS": ("ZhangATPNetLite", "YangGBCNetLite"),

    # 三个随机种子，对应表格 mean ± std over three random seeds
    "SEEDS": (777, 778, 779),

    # 训练参数。显存不够：把 PATCH_SIZE 改小，如 (48, 96, 96)；或者 BASE_CH 改 8
    "EPOCHS": 120,
    "BATCH_SIZE": 1,
    "PATCH_SIZE": (64, 128, 128),  # D,H,W
    "PATCHES_PER_EPOCH": 400,      # 每个 epoch 随机采多少 patch。调大更稳，调小更快
    "VAL_PATCHES": 80,
    "LR": 1e-4,
    "WEIGHT_DECAY": 1e-5,
    "BASE_CH": 16,
    "NUM_WORKERS": 0,              # Windows 环境推荐 0，避免多进程报错
    "AMP": True,                   # 有 NVIDIA GPU 时开启混合精度
    "EARLY_STOP_PATIENCE": 30,

    # sliding-window 测试参数
    "TEST_STRIDE_RATIO": 0.50,
    "THRESHOLD": 0.50,

    # CCTA 强度预处理；若你的 nrrd 已经归一化，可改 None
    "HU_CLIP": (-200, 800),

    # 目录名候选。你的图像目录截图里是 CTCA。
    "IMAGE_DIR_CANDIDATES": ("CTCA", "CCTA", "image", "images", "Image", "Images", "img", "imgs"),
    "LABEL_DIR_CANDIDATES": (
        "label", "labels", "Label", "Labels",
        "mask", "masks", "Mask", "Masks",
        "GT", "gt", "GroundTruth", "groundtruth",
        "Annotation", "Annotations", "annotation", "annotations",
        "SEG", "Seg", "seg", "segmentation", "Segmentations"
    ),

    # 若你的标签文件和图像文件在同一个目录，且标签名带这些关键词，也能自动识别
    "LABEL_NAME_KEYWORDS": ("label", "mask", "gt", "seg", "annotation"),
}


# =========================
# 1. 依赖检查与导入
# =========================
def _import_or_raise():
    missing = []
    try:
        import torch  # noqa
    except Exception:
        missing.append("torch")
    try:
        import scipy  # noqa
    except Exception:
        missing.append("scipy")
    try:
        import skimage  # noqa
    except Exception:
        missing.append("scikit-image")

    # nrrd 读取二选一：SimpleITK 或 pynrrd
    has_reader = False
    try:
        import SimpleITK  # noqa
        has_reader = True
    except Exception:
        pass
    try:
        import nrrd  # noqa
        has_reader = True
    except Exception:
        pass
    if not has_reader:
        missing.append("SimpleITK 或 pynrrd")

    if missing:
        print("\n缺少依赖：", ", ".join(missing))
        print("建议在终端运行：")
        print("pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        print("pip install SimpleITK scipy scikit-image pandas tqdm")
        raise SystemExit(1)


_import_or_raise()

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from tqdm import tqdm

try:
    import SimpleITK as sitk
    HAS_SITK = True
except Exception:
    HAS_SITK = False
try:
    import nrrd
    HAS_NRRD = True
except Exception:
    HAS_NRRD = False


# =========================
# 2. 基础工具
# =========================
def set_seed(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def natural_key(s: str):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def case_id_from_name(path: Path) -> str:
    stem = path.stem
    # .nii.gz 特殊处理
    if stem.endswith(".nii"):
        stem = Path(stem).stem
    lower = stem.lower()
    for kw in CONFIG["LABEL_NAME_KEYWORDS"]:
        lower = lower.replace("_" + kw, "").replace("-" + kw, "").replace(kw + "_", "").replace(kw + "-", "")
    nums = re.findall(r"\d+", lower)
    if nums:
        return nums[-1]
    return lower


def read_volume(path: Path) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """返回 array[D,H,W] 和 spacing[D,H,W]。"""
    suffix = ''.join(path.suffixes).lower()
    if suffix in [".npy"]:
        arr = np.load(path)
        return arr.astype(np.float32), (1.0, 1.0, 1.0)
    if suffix in [".npz"]:
        z = np.load(path)
        key = "arr_0" if "arr_0" in z.files else z.files[0]
        return z[key].astype(np.float32), (1.0, 1.0, 1.0)

    if HAS_SITK:
        img = sitk.ReadImage(str(path))
        arr = sitk.GetArrayFromImage(img)  # D,H,W
        sp_xyz = img.GetSpacing()          # x,y,z
        spacing = (float(sp_xyz[2]), float(sp_xyz[1]), float(sp_xyz[0]))
        return arr.astype(np.float32), spacing
    elif HAS_NRRD:
        arr, header = nrrd.read(str(path))  # 常见为 H,W,D 或 D,H,W，不保证
        spacing = (1.0, 1.0, 1.0)
        if arr.ndim == 3:
            # pynrrd 通常读出 x,y,z，这里转成 z,y,x
            arr = np.transpose(arr, (2, 1, 0))
        return arr.astype(np.float32), spacing
    else:
        raise RuntimeError("没有可用的 NRRD/NIfTI 读取库，请安装 SimpleITK。")


def preprocess_image(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    clip = CONFIG["HU_CLIP"]
    if clip is not None:
        arr = np.clip(arr, clip[0], clip[1])
    mean = float(arr.mean())
    std = float(arr.std())
    if std < 1e-6:
        std = 1.0
    arr = (arr - mean) / std
    return arr.astype(np.float32)


def preprocess_label(arr: np.ndarray) -> np.ndarray:
    return (arr > 0).astype(np.uint8)


def ensure_same_shape(img: np.ndarray, lab: np.ndarray, case_name: str):
    if img.shape == lab.shape:
        return img, lab
    # 尝试常见转置
    candidates = [
        lab,
        np.transpose(lab, (2, 1, 0)) if lab.ndim == 3 else lab,
        np.transpose(lab, (2, 0, 1)) if lab.ndim == 3 else lab,
        np.transpose(lab, (1, 2, 0)) if lab.ndim == 3 else lab,
    ]
    for c in candidates:
        if c.shape == img.shape:
            return img, c
    raise ValueError(f"图像和标签 shape 不一致：{case_name}, image={img.shape}, label={lab.shape}")


def list_volume_files(folder: Path) -> List[Path]:
    exts = (".nrrd", ".nhdr", ".nii", ".nii.gz", ".npy", ".npz")
    files = []
    for p in folder.rglob("*"):
        if p.is_file() and ''.join(p.suffixes).lower() in exts or (p.is_file() and p.suffix.lower() in exts):
            files.append(p)
    return sorted(files, key=lambda x: natural_key(x.name))


def find_first_existing(parent: Path, candidates: Tuple[str, ...]) -> Optional[Path]:
    for name in candidates:
        p = parent / name
        if p.exists() and p.is_dir():
            return p
    # 宽松匹配
    if parent.exists():
        dirs = [d for d in parent.iterdir() if d.is_dir()]
        for cand in candidates:
            for d in dirs:
                if d.name.lower() == cand.lower():
                    return d
    return None


def discover_cases(data_root: Path, split: str) -> List[Dict]:
    split_dir = data_root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"找不到 split 目录：{split_dir}")

    cases = []
    groups = [d for d in split_dir.iterdir() if d.is_dir()]
    # 兼容没有 Diseased/Normal，直接有 CTCA 的情况
    if find_first_existing(split_dir, CONFIG["IMAGE_DIR_CANDIDATES"]):
        groups = [split_dir]

    for group_dir in sorted(groups, key=lambda x: natural_key(x.name)):
        image_dir = find_first_existing(group_dir, CONFIG["IMAGE_DIR_CANDIDATES"])
        if image_dir is None:
            continue
        label_dir = find_first_existing(group_dir, CONFIG["LABEL_DIR_CANDIDATES"])

        img_files = list_volume_files(image_dir)
        if not img_files:
            continue

        if label_dir is not None:
            lab_files = list_volume_files(label_dir)
            lab_by_id = {case_id_from_name(p): p for p in lab_files}
            for img in img_files:
                cid = case_id_from_name(img)
                lab = lab_by_id.get(cid, None)
                if lab is None:
                    # 再试同名
                    same = [p for p in lab_files if p.stem.lower().replace(".nii", "") == img.stem.lower().replace(".nii", "")]
                    lab = same[0] if same else None
                if lab is not None:
                    cases.append({"image": img, "label": lab, "group": group_dir.name, "case": img.stem})
        else:
            # 标签和图像在同一层时的兜底
            all_files = list_volume_files(group_dir)
            label_like = [p for p in all_files if any(kw in p.stem.lower() for kw in CONFIG["LABEL_NAME_KEYWORDS"])]
            lab_by_id = {case_id_from_name(p): p for p in label_like}
            for img in img_files:
                cid = case_id_from_name(img)
                lab = lab_by_id.get(cid, None)
                if lab is not None:
                    cases.append({"image": img, "label": lab, "group": group_dir.name, "case": img.stem})

    if not cases:
        msg = [f"在 {split_dir} 没有找到可配对的 CTCA 和标签。"]
        msg.append("图像目录是 CTCA 时可正常识别；请检查同级目录是否有 Annotation/Annotations/Label/Mask 等标签文件夹。")
        msg.append("如果标签目录名不同，把它加到 CONFIG['LABEL_DIR_CANDIDATES']。")
        raise RuntimeError("\n".join(msg))
    return sorted(cases, key=lambda d: natural_key(d["group"] + d["case"]))


def print_dataset_summary(data_root: Path):
    print("\n========== 数据集扫描 ==========")
    for split in ["train", "val", "test"]:
        cases = discover_cases(data_root, split)
        group_count = {}
        for c in cases:
            group_count[c["group"]] = group_count.get(c["group"], 0) + 1
        print(f"{split}: {len(cases)} cases | {group_count}")
        print(f"  示例 image: {cases[0]['image']}")
        print(f"  示例 label: {cases[0]['label']}")
    print("================================\n")


# =========================
# 3. Patch 数据集
# =========================
class ASOCAPatchDataset(Dataset):
    def __init__(self, cases: List[Dict], patches_per_epoch: int, patch_size: Tuple[int, int, int], training: bool):
        self.cases = cases
        self.patches_per_epoch = int(patches_per_epoch)
        self.patch_size = tuple(int(x) for x in patch_size)
        self.training = training
        self.cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

    def __len__(self):
        return self.patches_per_epoch

    def _load_case(self, idx: int):
        if idx not in self.cache:
            c = self.cases[idx]
            img, _ = read_volume(c["image"])
            lab, _ = read_volume(c["label"])
            img, lab = ensure_same_shape(img, lab, c["case"])
            img = preprocess_image(img)
            lab = preprocess_label(lab)
            self.cache[idx] = (img, lab)
        return self.cache[idx]

    def _choose_center(self, lab: np.ndarray):
        D, H, W = lab.shape
        pd, ph, pw = self.patch_size
        # 70% 概率以血管体素为中心，缓解前景极少的问题
        if self.training and lab.sum() > 0 and random.random() < 0.70:
            coords = np.argwhere(lab > 0)
            z, y, x = coords[random.randrange(len(coords))]
        else:
            z = random.randint(0, max(D - 1, 0))
            y = random.randint(0, max(H - 1, 0))
            x = random.randint(0, max(W - 1, 0))
        return int(z), int(y), int(x)

    def _crop_pad(self, arr: np.ndarray, center: Tuple[int, int, int], is_label: bool):
        D, H, W = arr.shape
        pd, ph, pw = self.patch_size
        cz, cy, cx = center
        z0, y0, x0 = cz - pd // 2, cy - ph // 2, cx - pw // 2
        z1, y1, x1 = z0 + pd, y0 + ph, x0 + pw

        src_z0, src_y0, src_x0 = max(z0, 0), max(y0, 0), max(x0, 0)
        src_z1, src_y1, src_x1 = min(z1, D), min(y1, H), min(x1, W)

        out = np.zeros((pd, ph, pw), dtype=arr.dtype)
        if not is_label:
            out.fill(float(arr.min()))

        dst_z0, dst_y0, dst_x0 = src_z0 - z0, src_y0 - y0, src_x0 - x0
        out[dst_z0:dst_z0 + (src_z1 - src_z0),
            dst_y0:dst_y0 + (src_y1 - src_y0),
            dst_x0:dst_x0 + (src_x1 - src_x0)] = arr[src_z0:src_z1, src_y0:src_y1, src_x0:src_x1]
        return out

    def __getitem__(self, index):
        case_idx = random.randrange(len(self.cases)) if self.training else index % len(self.cases)
        img, lab = self._load_case(case_idx)
        center = self._choose_center(lab)
        ip = self._crop_pad(img, center, is_label=False)
        lp = self._crop_pad(lab, center, is_label=True)

        if self.training:
            # 简单 3D 数据增强
            if random.random() < 0.5:
                ip = ip[:, :, ::-1].copy(); lp = lp[:, :, ::-1].copy()
            if random.random() < 0.5:
                ip = ip[:, ::-1, :].copy(); lp = lp[:, ::-1, :].copy()
            if random.random() < 0.5:
                ip = ip[::-1, :, :].copy(); lp = lp[::-1, :, :].copy()
            if random.random() < 0.3:
                ip = ip + np.random.normal(0, 0.03, size=ip.shape).astype(np.float32)

        x = torch.from_numpy(ip[None]).float()       # [1,D,H,W]
        y = torch.from_numpy(lp.astype(np.float32))  # [D,H,W]
        return x, y


# =========================
# 4. 模型：Zhang / Yang 思路复现版
# =========================
class ConvBlock3D(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv3d(c1, c2, 3, padding=1, bias=False),
            nn.InstanceNorm3d(c2, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(c2, c2, 3, padding=1, bias=False),
            nn.InstanceNorm3d(c2, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class SEBlock3D(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        mid = max(c // r, 4)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(c, mid, 1), nn.ReLU(inplace=True),
            nn.Conv3d(mid, c, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return x * self.net(x)


class UNet3DSmall(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=16, attention=False):
        super().__init__()
        self.e1 = ConvBlock3D(in_ch, base)
        self.e2 = ConvBlock3D(base, base * 2)
        self.e3 = ConvBlock3D(base * 2, base * 4)
        self.e4 = ConvBlock3D(base * 4, base * 8)
        self.pool = nn.MaxPool3d(2)
        self.up3 = nn.ConvTranspose3d(base * 8, base * 4, 2, 2)
        self.d3 = ConvBlock3D(base * 8, base * 4)
        self.up2 = nn.ConvTranspose3d(base * 4, base * 2, 2, 2)
        self.d2 = ConvBlock3D(base * 4, base * 2)
        self.up1 = nn.ConvTranspose3d(base * 2, base, 2, 2)
        self.d1 = ConvBlock3D(base * 2, base)
        self.att3 = SEBlock3D(base * 4) if attention else nn.Identity()
        self.att2 = SEBlock3D(base * 2) if attention else nn.Identity()
        self.att1 = SEBlock3D(base) if attention else nn.Identity()
        self.out = nn.Conv3d(base, out_ch, 1)

    def forward_features(self, x):
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        x4 = self.e4(self.pool(x3))
        y = self.up3(x4)
        y = self.d3(torch.cat([y, x3], dim=1)); y = self.att3(y)
        y = self.up2(y)
        y = self.d2(torch.cat([y, x2], dim=1)); y = self.att2(y)
        y = self.up1(y)
        y = self.d1(torch.cat([y, x1], dim=1)); y = self.att1(y)
        return y

    def forward(self, x):
        return self.out(self.forward_features(x))


class ZhangATPNetLite(nn.Module):
    """Zhang 2024 ADE/HTL/BAI 思路的可运行简化复现：共享编码器 + 分割/中心线/关键点多任务头。"""
    def __init__(self, base=16):
        super().__init__()
        self.backbone = UNet3DSmall(in_ch=1, out_ch=1, base=base, attention=True)
        self.center_head = nn.Conv3d(base, 1, 1)
        self.key_head = nn.Conv3d(base, 1, 1)

    def forward(self, x):
        feat = self.backbone.forward_features(x)
        seg = self.backbone.out(feat)
        center = self.center_head(feat)
        key = self.key_head(feat)
        return {"seg": seg, "center": center, "key": key}


class YangGBCNetLite(nn.Module):
    """Yang 2025 几何级联思想的可运行简化复现：coarse UNet + refinement UNet。"""
    def __init__(self, base=16):
        super().__init__()
        self.coarse = UNet3DSmall(in_ch=1, out_ch=1, base=base, attention=False)
        self.refine = UNet3DSmall(in_ch=2, out_ch=1, base=base, attention=True)

    def forward(self, x):
        coarse = self.coarse(x)
        coarse_prob = torch.sigmoid(coarse)
        final = self.refine(torch.cat([x, coarse_prob], dim=1))
        return {"seg": final, "coarse": coarse}


def build_model(name: str, base: int):
    if name == "ZhangATPNetLite":
        return ZhangATPNetLite(base=base)
    if name == "YangGBCNetLite":
        return YangGBCNetLite(base=base)
    raise ValueError(f"未知模型：{name}")


# =========================
# 5. Loss 与辅助监督
# =========================
def dice_loss_from_logits(logits, target, eps=1e-6):
    prob = torch.sigmoid(logits).squeeze(1)
    target = target.float()
    dims = tuple(range(1, target.ndim))
    inter = (prob * target).sum(dims)
    den = prob.sum(dims) + target.sum(dims)
    dice = (2 * inter + eps) / (den + eps)
    return 1 - dice.mean()


def seg_loss(logits, target):
    # 前景极少，pos_weight 按 batch 自适应，限制最大值防止不稳定
    with torch.no_grad():
        pos = target.sum().clamp(min=1.0)
        neg = target.numel() - pos
        pw = (neg / pos).clamp(min=1.0, max=50.0)
    bce = F.binary_cross_entropy_with_logits(logits.squeeze(1), target.float(), pos_weight=pw)
    return 0.5 * bce + 0.5 * dice_loss_from_logits(logits, target)


def make_centerline_and_keypoint_targets(y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """y: [B,D,H,W] -> center/key [B,D,H,W]。CPU skeletonize，训练速度会慢一点但可运行。"""
    ys = y.detach().cpu().numpy().astype(np.uint8)
    centers = []
    keys = []
    for lab in ys:
        if lab.sum() == 0:
            sk = np.zeros_like(lab, dtype=np.uint8)
        else:
            sk = skeletonize(lab > 0).astype(np.uint8)
        # keypoint 简化：骨架端点/分叉点近似，用 3x3x3 邻域数量判断
        if sk.sum() > 0:
            neigh = ndi.convolve(sk.astype(np.uint8), np.ones((3, 3, 3), dtype=np.uint8), mode="constant", cval=0)
            key = ((sk > 0) & ((neigh <= 2) | (neigh >= 4))).astype(np.uint8)
            key = ndi.binary_dilation(key, iterations=1).astype(np.uint8)
        else:
            key = np.zeros_like(sk)
        centers.append(sk)
        keys.append(key)
    center_t = torch.from_numpy(np.stack(centers)).to(y.device).float()
    key_t = torch.from_numpy(np.stack(keys)).to(y.device).float()
    return center_t, key_t


def total_loss(outputs: Dict[str, torch.Tensor], y: torch.Tensor, model_name: str):
    loss = seg_loss(outputs["seg"], y)
    if model_name == "YangGBCNetLite" and "coarse" in outputs:
        loss = loss + 0.4 * seg_loss(outputs["coarse"], y)
    if model_name == "ZhangATPNetLite":
        center, key = make_centerline_and_keypoint_targets(y)
        loss_center = F.binary_cross_entropy_with_logits(outputs["center"].squeeze(1), center)
        loss_key = F.binary_cross_entropy_with_logits(outputs["key"].squeeze(1), key)
        loss = loss + 0.2 * loss_center + 0.1 * loss_key
    return loss


# =========================
# 6. 指标：Dice / clDice / ASD / HD95
# =========================
def dice_np(pred: np.ndarray, gt: np.ndarray, eps=1e-7) -> float:
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    return float((2.0 * np.logical_and(pred, gt).sum() + eps) / (pred.sum() + gt.sum() + eps))


def cldice_np(pred: np.ndarray, gt: np.ndarray, eps=1e-7) -> float:
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 and gt.sum() == 0:
        return 1.0
    if pred.sum() == 0 or gt.sum() == 0:
        return 0.0
    sp = skeletonize(pred).astype(bool)
    sg = skeletonize(gt).astype(bool)
    if sp.sum() == 0 or sg.sum() == 0:
        return 0.0
    tprec = np.logical_and(sp, gt).sum() / (sp.sum() + eps)
    tsens = np.logical_and(sg, pred).sum() / (sg.sum() + eps)
    return float((2 * tprec * tsens + eps) / (tprec + tsens + eps))


def surface_distances(pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]) -> np.ndarray:
    pred = pred.astype(bool); gt = gt.astype(bool)
    if pred.sum() == 0 or gt.sum() == 0:
        return np.array([np.nan], dtype=np.float32)
    struct = ndi.generate_binary_structure(3, 1)
    pred_border = pred ^ ndi.binary_erosion(pred, structure=struct, border_value=0)
    gt_border = gt ^ ndi.binary_erosion(gt, structure=struct, border_value=0)
    dt_gt = ndi.distance_transform_edt(~gt_border, sampling=spacing)
    dt_pred = ndi.distance_transform_edt(~pred_border, sampling=spacing)
    d1 = dt_gt[pred_border]
    d2 = dt_pred[gt_border]
    if len(d1) == 0 or len(d2) == 0:
        return np.array([np.nan], dtype=np.float32)
    return np.concatenate([d1, d2]).astype(np.float32)


def asd_hd95_np(pred: np.ndarray, gt: np.ndarray, spacing: Tuple[float, float, float]) -> Tuple[float, float]:
    ds = surface_distances(pred, gt, spacing)
    if np.isnan(ds).all():
        return float("nan"), float("nan")
    return float(np.nanmean(ds)), float(np.nanpercentile(ds, 95))


# =========================
# 7. Sliding-window 推理
# =========================
def compute_starts(dim: int, patch: int, stride: int) -> List[int]:
    if dim <= patch:
        return [0]
    starts = list(range(0, dim - patch + 1, stride))
    if starts[-1] != dim - patch:
        starts.append(dim - patch)
    return starts


def pad_to_at_least(arr: np.ndarray, min_shape: Tuple[int, int, int], value: float = 0):
    D, H, W = arr.shape
    pd, ph, pw = min_shape
    nd, nh, nw = max(D, pd), max(H, ph), max(W, pw)
    out = np.full((nd, nh, nw), value, dtype=arr.dtype)
    out[:D, :H, :W] = arr
    return out, (D, H, W)


@torch.no_grad()
def predict_volume(model: nn.Module, image: np.ndarray, device: torch.device, patch_size, stride_ratio=0.5) -> np.ndarray:
    model.eval()
    patch_size = tuple(int(x) for x in patch_size)
    stride = tuple(max(1, int(p * stride_ratio)) for p in patch_size)
    img_pad, orig_shape = pad_to_at_least(image, patch_size, value=float(image.min()))
    D, H, W = img_pad.shape
    pd, ph, pw = patch_size

    prob_sum = np.zeros((D, H, W), dtype=np.float32)
    count = np.zeros((D, H, W), dtype=np.float32)
    z_starts = compute_starts(D, pd, stride[0])
    y_starts = compute_starts(H, ph, stride[1])
    x_starts = compute_starts(W, pw, stride[2])

    for z in z_starts:
        for y in y_starts:
            for x in x_starts:
                patch = img_pad[z:z+pd, y:y+ph, x:x+pw]
                xt = torch.from_numpy(patch[None, None]).float().to(device)
                out = model(xt)
                logits = out["seg"] if isinstance(out, dict) else out
                prob = torch.sigmoid(logits)[0, 0].detach().cpu().numpy().astype(np.float32)
                prob_sum[z:z+pd, y:y+ph, x:x+pw] += prob
                count[z:z+pd, y:y+ph, x:x+pw] += 1.0
    prob = prob_sum / np.maximum(count, 1e-6)
    D0, H0, W0 = orig_shape
    return prob[:D0, :H0, :W0]


# =========================
# 8. 训练 / 验证 / 测试 / 汇总
# =========================
def evaluate_val_loss(model, loader, device, model_name):
    model.eval()
    losses = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device); y = y.to(device)
            out = model(x)
            loss = total_loss(out, y, model_name)
            losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 999.0


def train_one_seed(model_name: str, seed: int, train_cases, val_cases, out_dir: Path, device: torch.device):
    set_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(model_name, CONFIG["BASE_CH"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])
    scaler = GradScaler(enabled=(CONFIG["AMP"] and device.type == "cuda"))

    train_ds = ASOCAPatchDataset(train_cases, CONFIG["PATCHES_PER_EPOCH"], CONFIG["PATCH_SIZE"], training=True)
    val_ds = ASOCAPatchDataset(val_cases, CONFIG["VAL_PATCHES"], CONFIG["PATCH_SIZE"], training=False)
    train_loader = DataLoader(train_ds, batch_size=CONFIG["BATCH_SIZE"], shuffle=True, num_workers=CONFIG["NUM_WORKERS"], pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    best_val = 1e9
    best_epoch = -1
    bad = 0
    log_csv = out_dir / "train_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "best_val"])

    print(f"\n开始训练 {model_name} | seed={seed} | device={device}")
    for epoch in range(1, CONFIG["EPOCHS"] + 1):
        model.train()
        loss_list = []
        pbar = tqdm(train_loader, desc=f"{model_name} seed{seed} epoch {epoch}/{CONFIG['EPOCHS']}", ncols=110)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=(CONFIG["AMP"] and device.type == "cuda")):
                out = model(x)
                loss = total_loss(out, y, model_name)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            loss_list.append(float(loss.item()))
            pbar.set_postfix(loss=np.mean(loss_list))

        val_loss = evaluate_val_loss(model, val_loader, device, model_name)
        train_loss = float(np.mean(loss_list))
        print(f"Epoch {epoch}: train_loss={train_loss:.5f}, val_loss={val_loss:.5f}, best={best_val:.5f}")
        with open(log_csv, "a", newline="", encoding="utf-8-sig") as f:
            csv.writer(f).writerow([epoch, train_loss, val_loss, best_val])

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            bad = 0
            torch.save({"model": model.state_dict(), "model_name": model_name, "seed": seed, "epoch": epoch, "config": CONFIG}, out_dir / "best.pt")
        else:
            bad += 1
            if bad >= CONFIG["EARLY_STOP_PATIENCE"]:
                print(f"Early stopping: best_epoch={best_epoch}, best_val={best_val:.5f}")
                break

    return out_dir / "best.pt"


def test_checkpoint(model_name: str, ckpt_path: Path, test_cases: List[Dict], out_dir: Path, device: torch.device):
    print(f"\n开始测试 {model_name} | checkpoint={ckpt_path}")
    model = build_model(model_name, CONFIG["BASE_CH"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    pred_dir = out_dir / "predictions_npy"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for c in tqdm(test_cases, desc=f"Testing {model_name}", ncols=100):
        img, spacing = read_volume(c["image"])
        lab, _ = read_volume(c["label"])
        img, lab = ensure_same_shape(img, lab, c["case"])
        img_p = preprocess_image(img)
        lab = preprocess_label(lab)

        prob = predict_volume(model, img_p, device, CONFIG["PATCH_SIZE"], CONFIG["TEST_STRIDE_RATIO"])
        pred = (prob >= CONFIG["THRESHOLD"]).astype(np.uint8)
        np.save(pred_dir / f"{c['group']}_{c['case']}_pred.npy", pred)

        dsc = dice_np(pred, lab)
        cld = cldice_np(pred, lab)
        asd, hd95 = asd_hd95_np(pred, lab, spacing)
        rows.append({
            "group": c["group"], "case": c["case"],
            "dice": dsc, "cldice": cld, "asd": asd, "hd95": hd95,
            "image": c["image"].name, "label": c["label"].name
        })
        print(f"{c['group']}/{c['case']} | Dice={dsc:.4f} clDice={cld:.4f} ASD={asd:.4f} HD95={hd95:.4f}")

    per_case_csv = out_dir / "per_case_metrics.csv"
    with open(per_case_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    summary = {
        "method": model_name,
        "seed": ckpt.get("seed", ""),
        "dice": float(np.nanmean([r["dice"] for r in rows])),
        "cldice": float(np.nanmean([r["cldice"] for r in rows])),
        "asd": float(np.nanmean([r["asd"] for r in rows])),
        "hd95": float(np.nanmean([r["hd95"] for r in rows])),
    }
    summary_csv = out_dir / "seed_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader(); writer.writerow(summary)
    print("seed summary:", summary)
    return summary


def format_mean_std(vals: List[float], higher_better=True) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    return f"{np.nanmean(arr):.4f} ± {np.nanstd(arr, ddof=1):.4f}"


def aggregate_table(all_summaries: List[Dict], output_root: Path):
    methods = sorted(set(s["method"] for s in all_summaries))
    rows = []
    for m in methods:
        ss = [s for s in all_summaries if s["method"] == m]
        row = {
            "Method": m,
            "Mean Dice ↑": format_mean_std([s["dice"] for s in ss]),
            "clDice ↑": format_mean_std([s["cldice"] for s in ss]),
            "ASD (mm) ↓": format_mean_std([s["asd"] for s in ss], higher_better=False),
            "HD95 (mm) ↓": format_mean_std([s["hd95"] for s in ss], higher_better=False),
            "n_seeds": len(ss),
        }
        rows.append(row)

    final_csv = output_root / "final_table_rows.csv"
    with open(final_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    print("\n========== 可放入 Table I 的结果 ==========")
    for r in rows:
        print(r)
    print(f"\n已保存：{final_csv}")


# =========================
# 9. Main entry point
# =========================
def main():
    data_root = Path(CONFIG["DATA_ROOT"])
    output_root = Path(CONFIG["OUTPUT_ROOT"])
    output_root.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print_dataset_summary(data_root)
    train_cases = discover_cases(data_root, "train")
    val_cases = discover_cases(data_root, "val")
    test_cases = discover_cases(data_root, "test")

    all_summaries = []
    start_time = time.time()
    for model_name in CONFIG["MODELS"]:
        for seed in CONFIG["SEEDS"]:
            run_dir = output_root / model_name / f"seed_{seed}"
            ckpt = run_dir / "best.pt"
            if not ckpt.exists():
                ckpt = train_one_seed(model_name, seed, train_cases, val_cases, run_dir, device)
            else:
                print(f"\n发现已有权重，跳过训练：{ckpt}")
            summary_csv = run_dir / "seed_summary.csv"
            if summary_csv.exists():
                # 重新测试容易很慢，若已有 summary 就直接读；想重测可以删除 seed_summary.csv
                with open(summary_csv, "r", encoding="utf-8-sig") as f:
                    row = next(csv.DictReader(f))
                summary = {"method": row["method"], "seed": int(row["seed"]),
                           "dice": float(row["dice"]), "cldice": float(row["cldice"]),
                           "asd": float(row["asd"]), "hd95": float(row["hd95"])}
                print(f"\n发现已有测试结果，跳过测试：{summary_csv}")
            else:
                summary = test_checkpoint(model_name, ckpt, test_cases, run_dir, device)
            all_summaries.append(summary)

    aggregate_table(all_summaries, output_root)
    print(f"总耗时：{(time.time() - start_time) / 3600:.2f} 小时")


if __name__ == "__main__":
    main()
