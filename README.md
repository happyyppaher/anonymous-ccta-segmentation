# Anonymous Code for Peer Review

This repository provides an anonymized implementation for CCTA coronary artery segmentation. The code includes the main training and testing scripts, model definitions, utility functions, and external validation scripts used in the submitted manuscript.

The repository has been anonymized for peer review. The official repository and complete documentation will be released upon publication.

---

## Repository Structure

```text
.
├── dataset/              # Placeholder for ASOCA-style data or dataset configuration
├── imagecas/             # Scripts for ImageCAS preprocessing, fine-tuning, and testing
├── medhk23/              # Scripts for MedHK23/CCA external validation
├── models/               # Network architectures and model blocks
├── utils/                # Data loading, augmentation, losses, metrics, callbacks, loggers
├── train.py              # Main training script
├── test.py               # Main testing script
├── requirements.txt      # Python dependencies
├── .gitignore
└── README.md
```

---

## Main Components

This codebase contains the following components:

1. **Baseline segmentation models**

   * 3D U-Net baseline
   * 3D U-Net with clDice-related training
   * 3D U-Net with geometric loss

2. **Attention-enhanced multi-task segmentation model**

   * Multi-task segmentation framework
   * Residual dual-attention decoder
   * Auxiliary classification branch for vessel-aware learning

3. **Two-stage cascaded refinement framework**

   * Stage-1 coarse segmentation model
   * Test-time augmentation based uncertainty estimation
   * Stage-2 refinement network using CT image, Stage-1 probability map, and uncertainty map

4. **External validation scripts**

   * ImageCAS preprocessing, fine-tuning, and testing
   * MedHK23/CCA fine-tuning and testing
   * Ablation and comparison scripts

---

## Environment Setup

The code was developed with Python and PyTorch. A typical environment can be created as follows:

```bash
conda create -n ccta_seg python=3.10
conda activate ccta_seg
pip install -r requirements.txt
```

If CUDA is available, please install a PyTorch version compatible with your local CUDA driver.

---

## Data Preparation

Private clinical data are not included due to privacy and institutional restrictions. Please prepare the datasets locally before running the code.

### 1. ASOCA-style Dataset

The expected structure is:

```text
dataset/
├── train/
│   ├── Diseased/
│   │   └── CTCA/
│   └── Normal/
│       └── CTCA/
├── val/
│   ├── Diseased/
│   │   └── CTCA/
│   └── Normal/
│       └── CTCA/
└── test/
    ├── Diseased/
    │   └── CTCA/
    └── Normal/
        └── CTCA/
```

If your labels are stored in a separate folder, please make sure the corresponding label folder name is consistent with the data loader configuration, such as:

```text
labels/
masks/
Annotation/
Annotations/
```

The data loading logic can be adjusted in:

```text
utils/loaders.py
```

---

### 2. ImageCAS Dataset

For ImageCAS experiments, the preprocessed data are expected to follow the format:

```text
imagecas/
└── data/
    └── external_imagecas/
        ├── train_ft/
        │   ├── img_001.npy
        │   ├── lab_001.npy
        │   └── ...
        └── test/
            ├── img_201.npy
            ├── lab_201.npy
            └── ...
```

Each image-label pair should follow the naming rule:

```text
img_xxx.npy
lab_xxx.npy
```

The ImageCAS preprocessing and evaluation scripts are placed under:

```text
imagecas/
```

---

### 3. MedHK23/CCA Dataset

For MedHK23/CCA external validation, the expected structure is:

```text
medhk23/
└── data/
    └── train/
        ├── images/
        │   ├── case_001.nii.gz
        │   └── ...
        └── labels/
            ├── case_001.nii.gz
            └── ...
```

The image and label files should have matched filenames.

---

## Training

### Main training

To train the main model, run:

```bash
python train.py
```

Please check and update the dataset path and configuration in the script before running.

---

### ImageCAS fine-tuning

Example scripts are provided under:

```text
imagecas/
```

Typical usage:

```bash
python imagecas/Train_s1.py
python imagecas/Train_S2.py
```

Other comparison methods can be trained with:

```bash
python imagecas/Train_cldice.py
python imagecas/Train_Geometric.py
python imagecas/Train_Ablation.py
```

---

### MedHK23/CCA fine-tuning

Example scripts are provided under:

```text
medhk23/
```

Typical usage:

```bash
python medhk23/Train_s1.py
python medhk23/Train_S2.py
```

Comparison methods can be trained with:

```bash
python medhk23/Train_cldice.py
python medhk23/Train_Geometric.py
python medhk23/Train_Ablation.py
```

---

## Testing

### Main testing

```bash
python test.py
```

---

### ImageCAS testing

```bash
python imagecas/Test_base.py
python imagecas/Test_cldice.py
python imagecas/Test_Geometric.py
python imagecas/Test_s1.py
python imagecas/Test_S2.py
```

---

### MedHK23/CCA testing

```bash
python medhk23/Test_base.py
python medhk23/Test_cldice.py
python medhk23/Test_Geometric.py
python medhk23/Test_s1.py
python medhk23/Test_S2.py
```

---

## Evaluation Metrics

The code reports commonly used coronary artery segmentation metrics, including:

```text
Dice
clDice
HD95
ASD
```

For each testing script, case-level results are saved as CSV files. The CSV files can be used for statistical analysis and table generation.

---

## Model Weights

Pretrained weights and trained checkpoints are not included in this anonymous repository.

Please place model weights in the corresponding local folders before running the testing scripts. Example placeholder structure:

```text
runs/
└── train/
    └── example_exp/
        └── weights/
            └── best.pt
```

For two-stage cascade testing, both Stage-1 and Stage-2 weights are required.

---

## Notes on Reproducibility

The training and testing scripts include fixed random seeds for reproducibility. However, results may still vary slightly due to hardware, CUDA version, PyTorch version, and non-deterministic GPU operations.

For fair comparison, please use the same dataset split, preprocessing pipeline, patch size, and testing protocol across all methods.

---

## Privacy Notice

No private clinical data, patient information, institution-specific paths, or original medical images are included in this repository.

Users should ensure that any local data used with this code comply with the corresponding ethical approval, data license, and privacy regulations.

---

## Citation

The manuscript is currently under peer review. Citation information will be added after publication.

---

## License

The license will be added upon publication.
