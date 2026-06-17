import os
import shutil
import numpy as np
import nibabel as nib
from tqdm import tqdm
import torch
import torch.nn.functional as F

ROOT_DIR = r"data\ImageCAS_raw"

SUB_DIRS = ["1-200", "201-400", "401-600", "601-800", "801-1000"]

BASE_DIR = r"data\external_imagecas"

TARGET_SIZE = (128, 128, 128)
TRAIN_COUNT = 200


# ===========================================

def get_bbox_from_mask(mask, margin=5):
    mask = mask > 0
    if not np.any(mask): return None
    z, y, x = np.where(mask)
    d_min, d_max = np.min(z), np.max(z)
    h_min, h_max = np.min(y), np.max(y)
    w_min, w_max = np.min(x), np.max(x)
    d_min = max(0, d_min - margin);
    d_max = min(mask.shape[0], d_max + margin)
    h_min = max(0, h_min - margin);
    h_max = min(mask.shape[1], h_max + margin)
    w_min = max(0, w_min - margin);
    w_max = min(mask.shape[2], w_max + margin)
    return (d_min, d_max, h_min, h_max, w_min, w_max)


def normalize_ct_zscore(img_data):
    min_hu, max_hu = -500, 1000
    img_data = np.clip(img_data, min_hu, max_hu)
    mean = np.mean(img_data)
    std = np.std(img_data)
    return (img_data - mean) / (std + 1e-8)


def main():
    train_dir = os.path.join(BASE_DIR, "train_ft")
    test_dir = os.path.join(BASE_DIR, "test")

    print(f"Cleaning old data in {BASE_DIR}...")
    if os.path.exists(train_dir): shutil.rmtree(train_dir)
    if os.path.exists(test_dir): shutil.rmtree(test_dir)
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    print("Scanning all directories...")
    unique_files = {}  # Key: PatientID, Value: (img_path, lab_path)

    for sub in SUB_DIRS:
        curr_path = os.path.join(ROOT_DIR, sub)
        if not os.path.exists(curr_path):
            print(f"Skipping {sub} (Not found)")
            continue

        files = os.listdir(curr_path)
        img_files = [f for f in files if 'img' in f and f.endswith('.nii.gz')]

        for f in img_files:
            pid = ''.join(filter(str.isdigit, f.split('.')[0]))
            if not pid: continue

            lab_name = f.replace("img", "label")
            if not os.path.exists(os.path.join(curr_path, lab_name)):
                lab_name = f.replace("img", "mask")

            if os.path.exists(os.path.join(curr_path, lab_name)):
                if pid not in unique_files:
                    unique_files[pid] = (os.path.join(curr_path, f), os.path.join(curr_path, lab_name))

    sorted_pids = sorted(unique_files.keys(), key=lambda x: int(x))
    print(f"Total unique samples found: {len(sorted_pids)}")

    if len(sorted_pids) == 0:
        print("Error: No data found!")
        return

    train_pids = sorted_pids[:TRAIN_COUNT]
    test_pids = sorted_pids[TRAIN_COUNT:]

    print(f"Split: {len(train_pids)} for Training, {len(test_pids)} for Testing.")

    def process_batch(pids, save_dir, tag):
        for pid in tqdm(pids, desc=f"Processing {tag}"):
            img_path, lab_path = unique_files[pid]

            try:
                img_obj = nib.load(img_path)
                lab_obj = nib.load(lab_path)
                img_data = img_obj.get_fdata().astype(np.float32)
                lab_data = lab_obj.get_fdata().astype(np.float32)

                if img_data.shape[0] == 512 and img_data.shape[1] == 512:
                    img_data = img_data.transpose(2, 0, 1)
                    lab_data = lab_data.transpose(2, 0, 1)

                # ROI Crop
                bbox = get_bbox_from_mask(lab_data, margin=10)
                if bbox:
                    d1, d2, h1, h2, w1, w2 = bbox
                    img_data = img_data[d1:d2, h1:h2, w1:w2]
                    lab_data = lab_data[d1:d2, h1:h2, w1:w2]

                # Normalize
                img_data = normalize_ct_zscore(img_data)

                # Resize
                t_img = torch.from_numpy(img_data).unsqueeze(0).unsqueeze(0)
                t_lab = torch.from_numpy(lab_data).unsqueeze(0).unsqueeze(0)

                t_img = F.interpolate(t_img, size=TARGET_SIZE, mode='trilinear', align_corners=False)
                t_lab = F.interpolate(t_lab, size=TARGET_SIZE, mode='nearest')

                final_img = t_img.squeeze().numpy()
                final_lab = t_lab.squeeze().numpy().astype(np.uint8)
                final_lab[final_lab > 0] = 1

                np.save(os.path.join(save_dir, f"img_{pid}.npy"), final_img)
                np.save(os.path.join(save_dir, f"lab_{pid}.npy"), final_lab)

            except Exception as e:
                print(f"Error {pid}: {e}")

    process_batch(train_pids, train_dir, "Train Set")
    process_batch(test_pids, test_dir, "Test Set")

    print("\n全量数据准备完成！")


if __name__ == "__main__":
    main()