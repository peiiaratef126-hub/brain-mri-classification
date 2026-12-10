# System Architecture — Brain MRI Image Classification

## 1. System Overview & Core Design Goals
This project implements a reproducible, modular **Deep Learning** pipeline in **PyTorch** to classify Brain MRI scans into four clinical categories (`glioma`, `meningioma`, `notumor`, `pituitary`) and benchmark three distinct architectures under strictly controlled experimental conditions:
1. **Neural Network (NN / MLP)** baseline
2. **Convolutional Neural Network (CNN)** built from scratch
3. **Transfer Learning (`ResNet18`)** with two-stage training and fine-tuning

### Core Engineering Principles
- **Zero Local Bandwidth Execution:** All dataset downloads (Kaggle -> Colab) and GPU training occur exclusively on Google's cloud infrastructure (server-to-server). Local environments host only lightweight source code and synthetic unit tests.
- **Strict 5-Role Modularity:** The codebase mirrors the 5-role project specification 1-to-1 while enforcing rigid data, tensor, and artifact contracts between stages.
- **Session-Resilient Persistence:** Google Colab local SSD (`/content/`) is used for fast image I/O, while **Google Drive** acts as the durable artifact store for splits, checkpoints, logs, predictions, and figures.

---

## 2. Repository & Execution Topology

```text
brain-mri-classification/
├── ARCHITECTURE.md           # System architecture & strict interface contracts
├── README.md                 # Project guide, Colab workflow, and benchmark table
├── GEMINI.md                 # Persistent engineering guardrails for AI agents
├── requirements.txt          # Minimal Colab-delta dependencies (e.g., kagglehub)
├── .gitignore                # Excludes weights, raw data, caches, and secrets
├── final_notebook.ipynb      # Master Google Colab notebook mapping Roles 1–5
├── src/
│   ├── __init__.py
│   ├── config.py             # Centralized seeds, paths, LRs, T4 & runtime flags
│   ├── dataset.py            # Role 1: Colab download, EDA, cleaning, split, DataLoaders
│   ├── models/
│   │   ├── __init__.py
│   │   ├── nn.py             # Role 2: MLP with AdaptiveAvgPool2d downsampling
│   │   ├── cnn.py            # Role 3: Custom 4-block CNN from scratch
│   │   └── transfer.py       # Role 4: ResNet18 two-stage Transfer Learning
│   ├── train.py              # Unified AMP training engine, idempotency, VRAM cleanup
│   └── evaluate.py           # Role 5: Metrics, comparison plots & medical error analysis
└── tests/
    ├── test_config_guard.py  # Config constants & Colab Runtime Guard verification
    ├── test_dataset.py       # Synthetic cleaning, relative-path split & DataLoader tests
    ├── test_models.py        # Tensor shape, logit, gradient & param-budget tests
    ├── test_train_eval.py    # Synthetic 1-epoch smoke test & evaluation artifact tests
    └── test_notebook.py      # Notebook JSON validity, 5-role structure & secret scan
```

### Cloud Execution Flow (Colab + Drive)
```text
[Private GitHub Repo] --(Colab Secrets PAT / getpass)--> [Colab Runtime (/content/repo)]
[Kaggle Dataset]      --(kagglehub, server-to-server)--> [Colab Fast SSD (/content/data)]
[Colab T4 GPU Engine] --(checkpoints, CSVs, JSONs, PNGs)--> [Google Drive (/MyDrive/brain-mri-classification/artifacts)]
```

---

## 3. Runtime Guards & Local Protection
1. **Colab-Only Runtime Guard:** Both `download_dataset()` in `src/dataset.py` and full-training entry points in `src/train.py` enforce:
   ```python
   def assert_colab_runtime() -> None:
       if "google.colab" not in sys.modules:
           raise RuntimeError(
               "Execution aborted: Dataset download and full training are restricted "
               "to Google Colab to protect local internet bandwidth."
           )
   ```
2. **No Heavy Local Installs:** Local development must NEVER install `torch`, `torchvision`, or full `requirements.txt`. Local checks adapt to already-installed packages and rely exclusively on synthetic tensors and temporary mock directories.
3. **Private Repository Sync in Colab:** `final_notebook.ipynb` retrieves a GitHub Personal Access Token safely via `google.colab.userdata.get("GITHUB_TOKEN")` with an interactive `getpass.getpass()` fallback. Tokens are never hardcoded, echoed, or written to tracked files.

---

## 4. Centralized Configuration Contract (`src/config.py`)
All modules import shared constants from `src/config.py`:
- **Reproducibility:** `SEED = 42` applied across Python `random`, `numpy`, `torch`, and `torch.cuda`.
- **Class Mapping (Alphabetical & Immutable):**
  ```python
  CLASS_TO_IDX = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}
  IDX_TO_CLASS = {v: k for k, v in CLASS_TO_IDX.items()}
  NUM_CLASSES = 4
  ```
- **Image & Loader Settings:** `IMG_SIZE = 224`, `BATCH_SIZE = 32`, `NUM_WORKERS = 2` (calibrated to Colab T4's 2 vCPUs), `IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)`.
- **Optimization & Training Hyperparameters:**
  - `NN_LR = 1e-3`, `CNN_LR = 1e-3`
  - `TRANSFER_STAGE1_LR = 1e-3` (head only), `TRANSFER_STAGE2_LR = 1e-4` (fine-tuning `layer4` + `fc`)
  - `WEIGHT_DECAY = 1e-4`, `EARLY_STOPPING_PATIENCE = 5`, `LR_SCHEDULER_PATIENCE = 2`
- **Persistence & Control Flags:**
  - `DRIVE_ARTIFACT_DIR = Path("/content/drive/MyDrive/brain-mri-classification/artifacts")`
  - `SMOKE_TEST = False` (1 epoch, 2 batches per model for fast end-to-end validation)
  - `FORCE_RETRAIN = False` (idempotent skip when Drive artifacts already exist)

---

## 5. Role-by-Role Interface Contracts

### Role 1 — Dataset & Preprocessing (`src/dataset.py`)
- **Dataset:** `masoudnickparvar/brain-tumor-mri-dataset` (7,200 MRI scans: `Training/` = 5,600 [1,400/class], `Testing/` = 1,600 [400/class]).
- **Dynamic Root Resolution:** Uses `Path.rglob` (case-insensitive) to locate `Training` and `Testing` under the `kagglehub` download path so nested directories never break loading.
- **Data Cleaning & EDA:**
  - Verifies readability via `PIL.Image.verify()` and flags corrupted files.
  - Computes perceptual/byte hash duplicate statistics.
  - Converts all images unconditionally to 3-channel **RGB** (`img.convert("RGB")`).
  - Saves `eda_class_distribution.png` and `eda_sample_grid.png` to Google Drive.
- **Stratified Split & Relative-Path Rule:**
  - `Testing/` (1,600 images) remains strictly untouched until final evaluation.
  - `Training/` (5,600 images) is split using `StratifiedShuffleSplit` / `train_test_split(..., stratify=y, random_state=42)` into **80% Train (4,480)** and **20% Val (1,120)**.
  - Saved to Drive as `splits.csv` with schema: `filepath,label,class_idx,split`.
  - **CRITICAL:** `filepath` stores **ONLY relative paths** from `DATASET_ROOT` (e.g., `Training/glioma/Tr-gl_0010.jpg`) and is joined dynamically with `DATASET_ROOT` at runtime so Colab session restarts never trigger `FileNotFoundError`.
- **Transforms & Visualization Utility:**
  - **Train Transform (Medically Safe):** Resize `(224, 224)`, `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=10)`, `ColorJitter(brightness=0.1, contrast=0.1)`, `ToTensor()`, `Normalize(IMAGENET_MEAN, IMAGENET_STD)`. Aggressive random cropping is explicitly forbidden to prevent cropping out small tumors.
  - **Val / Test Transform:** Resize `(224, 224)`, `ToTensor()`, `Normalize(IMAGENET_MEAN, IMAGENET_STD)`.
  - **`denormalize(tensor)`:** Reverses ImageNet normalization and clamps to `[0, 1]` for accurate MRI sample and error-analysis plotting.

### Unified Model Contract (Roles 2, 3, 4)
- **Input Tensor:** `(Batch, 3, 224, 224)` from the shared Role 1 DataLoaders.
- **Output Tensor:** Raw unnormalized logits `(Batch, 4)` — **NO Softmax inside `forward()`** (paired directly with `nn.CrossEntropyLoss`).

### Role 2 — Neural Network Baseline (`src/models/nn.py`)
- **Class:** `BrainTumorNN(nn.Module)`
- **Input Adaptation:** Applies `nn.AdaptiveAvgPool2d((32, 32))` before `nn.Flatten()` to compress `3 x 224 x 224` (150,528 features -> ~77M params in layer 1) down to `3 x 32 x 32` (3,072 features), keeping total parameters compact, fast on T4, and resistant to immediate overfitting while still consuming the exact shared `224x224` DataLoader.
- **MLP Backbone:** `Linear(3072, 512) -> BatchNorm1d -> ReLU -> Dropout(0.4) -> Linear(512, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(256, 4)`.

### Role 3 — Custom CNN from Scratch (`src/models/cnn.py`)
- **Class:** `BrainTumorCNN(nn.Module)`
- **Architecture:** 4 convolutional feature-extraction blocks (`3 -> 32 -> 64 -> 128 -> 256`), each structured as `Conv2d(kernel_size=3, padding=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2)`, followed by `nn.AdaptiveAvgPool2d((1, 1))` (Global Average Pooling), `Flatten`, `Dropout(0.4)`, `Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 4)`.

### Role 4 — Transfer Learning (`src/models/transfer.py`)
- **Class:** `BrainTumorResNet18(nn.Module)`
- **Backbone:** `torchvision.models.resnet18(weights=ResNet18_Weights.DEFAULT if use_pretrained else None)` (modern API; never uses deprecated `pretrained=True`).
- **Classifier Head:** Replaces `fc` with `Dropout(0.3) -> Linear(512, 4)`.
- **Two-Stage Helpers:**
  - `freeze_backbone()`: Freezes all layers except `fc` for Stage 1 feature extraction (`LR = 1e-3`).
  - `unfreeze_for_finetuning()`: Unfreezes `layer4` and `fc` for Stage 2 fine-tuning (`LR = 1e-4`).

### Unified Training Engine (`src/train.py`)
- **Mixed Precision:** Uses `torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))` and `torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))` for ~2x faster T4 execution with clean CPU fallback.
- **Optimization Controls:** `AdamW`, `ReduceLROnPlateau` monitoring `val_loss`, and `EarlyStopping` saving the best validation-loss checkpoint (`best_<model>.pth`) directly to Google Drive.
- **Idempotency:** Checks whether `best_<model>.pth`, `history_<model>.json`, and `test_preds_<model>.csv` already exist on Drive; skips retraining unless `FORCE_RETRAIN=True`.
- **Explicit VRAM Hygiene:** Between models, executes:
  ```python
  del model, optimizer
  gc.collect()
  if torch.cuda.is_available():
      torch.cuda.empty_cache()
  ```

### Role 5 — Evaluation & Medical Error Analysis (`src/evaluate.py`)
- **Decoupled Artifact Loading:** Reads `history_<model>.json` and `test_preds_<model>.csv` directly from Drive, allowing full evaluation and visualization even after a Colab reconnect without reloading model weights.
- **Metrics:** Test Accuracy, Macro Precision, Macro Recall, Macro F1-score, per-class metrics, Parameter count, Training duration, and **Clinical Tumor Recall** (explicitly tracking false negatives where tumor classes are misclassified as `notumor`).
- **Visualizations (Saved to Drive):**
  - `comparison_curves.png`: Side-by-side Train/Val Accuracy & Loss curves across NN, CNN, and ResNet18.
  - `confusion_matrix_<model>.png`: Normalized and raw Confusion Matrices for each model.
  - `error_analysis_<model>.png`: Grid of denormalized misclassified test MRIs showing true label, predicted label, and prediction confidence.

---

## 6. Google Drive Artifacts Manifest

All outputs are persisted under `/content/drive/MyDrive/brain-mri-classification/artifacts/`:

| File Name | Produced By | Schema / Purpose |
|---|---|---|
| `splits.csv` | Role 1 | `filepath,label,class_idx,split` (relative paths only) |
| `eda_class_distribution.png` | Role 1 | Bar chart of image counts across the 4 classes |
| `eda_sample_grid.png` | Role 1 | Denormalized sample MRIs per class with original dimensions |
| `best_nn.pth`, `best_cnn.pth`, `best_transfer.pth` | Roles 2–4 | Best PyTorch `state_dict` weights per model |
| `history_nn.json`, `history_cnn.json`, `history_transfer.json` | Roles 2–4 | Epoch-level `train_loss`, `val_loss`, `train_acc`, `val_acc`, `param_count`, `train_time_sec` |
| `test_preds_nn.csv`, `test_preds_cnn.csv`, `test_preds_transfer.csv` | Roles 2–4 | `filepath,y_true,y_pred,prob_0,prob_1,prob_2,prob_3` |
| `model_comparison.csv` | Role 5 | Consolidated benchmark table across all 3 architectures |
| `comparison_curves.png` | Role 5 | Multi-model Accuracy & Loss comparison curves |
| `confusion_matrix_<model>.png` | Role 5 | Individual 4x4 Confusion Matrix per architecture |
| `error_analysis_<model>.png` | Role 5 | Misclassified MRI grid with clinical false-negative highlights |

---

## 7. Master Notebook Cell Map (`final_notebook.ipynb`)
1. **Setup & Sync:** Mount Drive, verify T4 GPU, authenticate private GitHub repo via Colab Secrets (`GITHUB_TOKEN`) / `getpass`, `git clone`/`git pull`, install only missing lightweight packages (`kagglehub`), configure `SMOKE_TEST` and `FORCE_RETRAIN`.
2. **Role 1 (4 Sequential Cells):**
   - Cell 1.1: Download Kaggle dataset server-to-server to `/content/` via `kagglehub`.
   - Cell 1.2: Run data integrity & duplicate cleaning, class distribution EDA, and sample MRI grid.
   - Cell 1.3: Create/load stratified 80/20 Train/Val split with relative paths persisted to Drive (`splits.csv`).
   - Cell 1.4: Instantiate shared `train_loader`, `val_loader`, `test_loader` and verify tensor batch shapes.
3. **Role 2:** Build, train/load, and test `BrainTumorNN` + VRAM cleanup.
4. **Role 3:** Build, train/load, and test `BrainTumorCNN` + VRAM cleanup.
5. **Role 4:** Build, run two-stage train/fine-tune/load, and test `BrainTumorResNet18` + VRAM cleanup.
6. **Role 5:** Aggregate Drive artifacts, display comparison table & Tumor Recall report, render curves/Confusion Matrices/error grids, and output final best-model discussion summary.
