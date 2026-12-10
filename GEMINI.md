# GEMINI.md — Persistent Engineering Guardrails (`brain-mri-classification`)

All contributors and AI engineering agents working in this repository MUST strictly enforce the following non-negotiable rules.

## 1. Zero Local Bandwidth & Zero Heavy Local Installs
- **NEVER** download the Kaggle dataset (`masoudnickparvar/brain-tumor-mri-dataset`) locally.
- **NEVER** download pretrained model weights (e.g., `ResNet18_Weights.DEFAULT`) locally. All local model tests MUST set `use_pretrained=False` (`weights=None`).
- **NEVER** install heavy ML libraries locally (`pip install torch`, `pip install torchvision`, `pip install -r requirements.txt`, or large wheel downloads).
- Server-to-server downloads and GPU training run exclusively inside **Google Colab (T4 GPU)** with artifacts persisted to **Google Drive**.

## 2. Programmatic Colab Runtime Guard
- `assert_colab_runtime()` (`"google.colab" not in sys.modules` -> `RuntimeError`) MUST remain active inside `download_dataset()` (`src/dataset.py`) and full-training entry points (`src/train.py`).
- Never bypass or weaken this guard; tests verify it using `unittest.mock.patch.dict(sys.modules, ...)` or isolated local calls.

## 3. Data Integrity, Relative Paths & Medical Safety
- **Dynamic Root Discovery:** Locate `Training` and `Testing` dynamically via case-insensitive `Path.rglob` under `DATASET_ROOT`.
- **Relative Paths Only:** `splits.csv` MUST store ONLY relative paths from `DATASET_ROOT` (schema: `filepath,label,class_idx,split`) and resolve them dynamically at runtime so Colab restarts never fail with `FileNotFoundError`.
- **Fixed Alphabetical Mapping:** `CLASS_TO_IDX = {"glioma": 0, "meningioma": 1, "notumor": 2, "pituitary": 3}` is immutable across all 5 roles.
- **Medically Safe Augmentation:** Never apply aggressive random cropping (`RandomResizedCrop` / `RandomCrop`) that could crop out small brain tumors.

## 4. Model, AMP & T4 VRAM Hygiene Contracts
- Every model (`BrainTumorNN`, `BrainTumorCNN`, `BrainTumorResNet18`) consumes `(B, 3, 224, 224)` and outputs raw `(B, 4)` logits (**NO Softmax in `forward()`**).
- `BrainTumorNN` MUST use `nn.AdaptiveAvgPool2d((32, 32))` before `Flatten()` to avoid parameter explosion.
- `BrainTumorResNet18` MUST use modern `ResNet18_Weights.DEFAULT` (never deprecated `pretrained=True`).
- `src/train.py` MUST use `torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda"))` and `torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))` with clean CPU fallback.
- Explicitly free VRAM between models:
  ```python
  del model, optimizer
  gc.collect()
  if torch.cuda.is_available():
      torch.cuda.empty_cache()
  ```

## 5. Adaptive Local Verification Gate (Before Every Commit)
1. Run `python -m py_compile` on every created/modified `.py` file.
2. Inspect installed local packages (`python -c "import torch, torchvision, sklearn, matplotlib"`) without installing anything:
   - **If installed locally:** run full synthetic tensor/image unit tests (`use_pretrained=False`).
   - **If NOT installed locally:** run `python -m py_compile`, AST/static signature & contract checks, standard-library / Pillow unit tests (Colab Runtime Guard, `src/config.py`, relative-path `splits.csv` & image verification, notebook JSON/cell-order/secret scan), and state explicitly in the commit's Verification section that PyTorch execution tests are deferred to Colab `SMOKE_TEST=True`.
3. Never commit broken, untested, or unverified code.

## 6. Commit & Security Policy
- **Multi-line Conventional Commits ONLY:** Pass rich, multi-line messages directly via stdin (`git commit -F - << 'EOF' ... EOF`) following the project template (`Role / Milestone`, `Summary`, `Changes Made`, `Architectural & Engineering Decisions`, `Verification & Test Results`).
- **No Temporary Commit Files:** Never leave `COMMIT_EDITMSG` or temporary message files in the workspace.
- **Zero Hardcoded Secrets:** Never commit PATs, `GITHUB_TOKEN`, `.env`, or `kaggle.json`. `final_notebook.ipynb` must authenticate strictly via `google.colab.userdata.get("GITHUB_TOKEN")` with a `getpass.getpass()` fallback.
