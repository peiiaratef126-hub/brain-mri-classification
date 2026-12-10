# Brain MRI Image Classification (NN vs. Custom CNN vs. Transfer Learning)

<!-- COLAB_LINK_PLACEHOLDER: Replace the URL below with the final Google Colab notebook link upon deployment -->
> **Google Colab Notebook:** *(Link & "Open in Colab" badge will be added here once the final Colab notebook URL is ready.)*

A modular, reproducible **PyTorch** Deep Learning project for 4-class **Brain Tumor MRI Classification** comparing a **Neural Network (MLP)**, a **Custom CNN built from scratch**, and **Two-Stage Transfer Learning (`ResNet18`)** on the exact same stratified splits and shared DataLoaders.

Designed specifically for **zero local internet bandwidth usage**: all Kaggle dataset downloads and T4 GPU training execute strictly inside **Google Colab**, while checkpoints, splits, metrics, and figures persist automatically to **Google Drive**.

---

## 1. Dataset Overview
- **Source:** [Brain Tumor MRI Dataset (Masoud Nickparvar — Kaggle)](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)
- **Total Images:** 7,200 MRI scans (clean, deduplicated, leak-free split)
- **Classes (Fixed Alphabetical Mapping):**
  - `0`: `glioma`
  - `1`: `meningioma`
  - `2`: `notumor`
  - `3`: `pituitary`
- **Splits:**
  - `Training` (4,480 images — 80% stratified from original `Training/`)
  - `Validation` (1,120 images — 20% stratified from original `Training/`)
  - `Testing` (1,600 images — strictly isolated original `Testing/` folder, 400 per class)

---

## 2. Project Structure & 5-Role Alignment

| Project Role | Responsibility | Module / Deliverable |
|---|---|---|
| **Role 1: Dataset & Preprocessing** | Kaggle Colab download, EDA, sample visualization, corrupted/duplicate check, stratified split (`splits.csv` with relative paths), RGB/224x224 normalization, shared DataLoaders | `src/dataset.py` + Notebook Role 1 (4 cells) |
| **Role 2: Neural Network (NN)** | Input adaptation (`AdaptiveAvgPool2d((32, 32))` + Flatten), MLP architecture, training, Accuracy/Loss tracking, model & results persistence | `src/models/nn.py` + `src/train.py` |
| **Role 3: Custom CNN** | 4-block CNN built from scratch (`Conv2d + BN + ReLU + MaxPool` + GAP), training on shared DataLoaders, model & results persistence | `src/models/cnn.py` + `src/train.py` |
| **Role 4: Transfer Learning** | `ResNet18` (`ResNet18_Weights.DEFAULT`), custom 4-class head, Stage 1 feature extraction + Stage 2 fine-tuning (`layer4` + `fc` at `1e-4`), persistence | `src/models/transfer.py` + `src/train.py` |
| **Role 5: Evaluation & Integration** | Multi-model comparison table, Precision/Recall/F1, Clinical Tumor Recall, Confusion Matrices, Loss/Accuracy curves, misclassified MRI error analysis, final Notebook | `src/evaluate.py` + `final_notebook.ipynb` |

For full technical specifications, tensor contracts, and Google Drive artifact schemas, see [`ARCHITECTURE.md`](./ARCHITECTURE.md).

---

## 3. Running on Google Colab (Zero Local Bandwidth Workflow)

> **Important:** Do **NOT** download the Kaggle dataset or install PyTorch locally. Run `final_notebook.ipynb` inside **Google Colab**.

### Step 1: Configure Private Repo Access in Colab Secrets
Because this repository is **private**, create a GitHub Fine-Grained Personal Access Token (with `Contents: Read-only` access to `brain-mri-classification`):
1. Open Google Colab and click the **Key (Secrets)** icon in the left sidebar.
2. Add a secret named **`GITHUB_TOKEN`** with your token value and enable **Notebook access**.
3. *(Alternative)* If you skip Secrets, the setup cell will prompt securely via `getpass` at runtime without saving or printing your token.

### Step 2: Select GPU Runtime
In Google Colab, navigate to **Runtime -> Change runtime type -> T4 GPU**.

### Step 3: Run Smoke Test First (Recommended)
1. In the setup cell of `final_notebook.ipynb`, set `SMOKE_TEST = True` and run all cells.
2. Verify in ~60 seconds that Kaggle downloads server-to-server, all 3 models train for 1 epoch on 2 batches, and artifacts write cleanly to `/content/drive/MyDrive/brain-mri-classification/artifacts/`.

### Step 4: Run Full Training & Evaluation
1. Set `SMOKE_TEST = False` (and `FORCE_RETRAIN = True` if clearing smoke-test artifacts) and run all cells.
2. If Colab disconnects mid-run, simply re-run the notebook with `FORCE_RETRAIN = False`—already-trained models are automatically loaded from Google Drive.

---

## 4. Model Benchmark Comparison (Test Set — 1,600 MRI Scans)

*(Populated automatically by Role 5 `src/evaluate.py` after full Colab T4 training.)*

| Model | Parameters | Training Time | Test Accuracy | Macro Precision | Macro Recall | Macro F1 | Min Tumor Recall (vs. `notumor` FN) |
|---|---|---|---|---|---|---|---|
| **NN (MLP Baseline)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Custom CNN (Scratch)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |
| **Transfer Learning (ResNet18)** | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

---

## 5. Key Engineering Safeguards
- **Colab Runtime Guard:** Prevents accidental local dataset downloads or full training runs (`'google.colab' in sys.modules`).
- **Relative-Path Splits:** `splits.csv` stores relative paths only so Colab restarts never break file lookups.
- **Medically Safe Augmentation:** Restricts training augmentations to mild rotation (`±10°`), horizontal flip, and slight brightness/contrast jitter (no aggressive cropping).
- **AMP Mixed Precision & VRAM Hygiene:** Speeds up T4 training while clearing CUDA memory between models to avoid OOM errors.
- **Clinical Error Analysis:** Highlights false negatives where tumor MRIs are misclassified as `notumor`, alongside denormalized visual inspection grids.
