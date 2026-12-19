# Technical Project Report: Face Emotion Recognition AI

**Project #37** | **GitHub:** `yukthashreegr15ganesh-hub` | **Date:** December 2026

---

## 1. Executive Summary
This report documents the end-to-end engineering, experimentation, evaluation, explainability, and deployment-ready local implementation of **Face Emotion Recognition AI**, a practical open-source computer vision system classifying seven facial expression categories from the canonical **FER2013** dataset.

After rigorous MD5 deduplication to eliminate cross-split data leakage, a custom 4-block PyTorch CNN (**4,819,527** parameters, **18.42 MB** checkpoint) achieved **68.42% test accuracy**, **65.93% macro F1-score**, and **67.99% weighted F1-score** across **3,572** held-out unique test images — closely matching human-level benchmark agreement reported for FER2013 (~65–68%).

---

## 2. Dataset Audit & Leakage Prevention
- **Source:** Canonical FER2013 splits (`AutumnQiu/fer2013` public Hugging Face mirror of the ICML 2013 challenge dataset).
- **Raw Counts:** 28,709 (train) + 3,589 (val) + 3,589 (test) = **35,887 images** (`48×48` grayscale).
- **Integrity Findings:**
  - Missing cells: `0`
  - Corrupted images: `0`
  - Invalid labels: `0`
  - Raw internal exact duplicates: `1,236` (train), `26` (val), `17` (test)
  - Cross-split leakage caught and removed: **`703`** train images overlapping val/test, **`46`** val images overlapping test.
- **Clean Counts:** `26,942` (train) + `3,520` (val) + `3,572` (test) = **34,034 unique images**.
- **Train-Only Normalization:** `mean = 0.505199`, `std = 0.254684`.
- **Class Imbalance:** `Happy` (7,031) vs. `Disgust` (352) → **19.97× imbalance ratio**.

---

## 3. Methodology

### 3.1 Data Augmentation (Training Split Only)
- Random horizontal flip (`p=0.5`)
- Random affine rotation (`±12°`), translation (`±8%`), scale (`0.92–1.08`)
- Mild brightness/contrast jitter (`0.18`)
- Light random erasing (`p=0.15`, `scale=(0.02, 0.08)`)
- Validation and test sets received deterministic grayscale resizing and train-mean/std normalization only.

### 3.2 Class Imbalance Handling
Square-root-dampened inverse-frequency class weights (`damp_power = 0.35`), normalized to unit mean:
- `Angry`: `0.8635`
- `Disgust`: `1.9824`
- `Fear`: `0.8618`
- `Happy`: `0.6950`
- `Sad`: `0.8013`
- `Surprise`: `1.0031`
- `Neutral`: `0.7930`

### 3.3 Model Architecture (`EmotionCNN-v1`)
A compact custom VGG-style CNN avoiding pretrained black boxes:
- Three downsampling blocks (`64 → 128 → 256` channels) with two `3×3` conv layers, `BatchNorm2d`, `ReLU`, `MaxPool2d(2)`, and progressive `Dropout2d` (`0.15`, `0.20`, `0.25`).
- A fourth `512`-channel block (`6×6` spatial map preserved intentionally for sharper **Grad-CAM** localization).
- `AdaptiveAvgPool2d(1×1)` followed by `Dropout(0.45) → FC(512→256) → BN → ReLU → Dropout(0.35) → FC(256→7)`.
- Total trainable parameters: **4,819,527**.

### 3.4 Training Setup
- Hardware: **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`torch 2.5.1+cu124`, mixed precision AMP)
- Seed: `42`
- Optimizer: `AdamW` (`lr=1e-3`, `weight_decay=1e-2`)
- Scheduler: `CosineAnnealingLR` (`T_max=65`, `eta_min=1e-5`)
- Loss: `CrossEntropyLoss` with label smoothing `0.05` and tempered class weights (unweighted cross-entropy for validation)
- Gradient clipping: `max_norm = 2.0`
- Early stopping patience: `14` epochs
- Duration: **1,760.22 s** (~29.3 min)
- Best checkpoint saved at **epoch 64**: `val_accuracy = 67.33%`, `val_loss = 0.90689`

---

## 4. Held-Out Test Evaluation (`n = 3,572`)
| Metric | Value |
| :--- | :---: |
| Test Accuracy | **68.42%** |
| Macro Precision | **65.97%** |
| Macro Recall | **66.38%** |
| Macro F1-Score | **65.93%** |
| Weighted Precision | **68.09%** |
| Weighted Recall | **68.42%** |
| Weighted F1-Score | **67.99%** |

### Key Error Analysis Insights
1. **Imbalance Mitigation Worked:** Despite having only `352` training examples, *Disgust* reached **64.29% F1** (`63.16%` precision, `65.45%` recall) — far higher than unweighted baselines typically achieve.
2. **Strongest Classes:** *Happy* (**88.85% F1**) and *Surprise* (**76.61% F1**) show distinct high-contrast cues (smile corners, wide open jaw).
3. **Hardest Ambiguities (Confusion Matrix):**
   - *Fear* (`47.50%` F1) was misclassified primarily as *Sad* (`19%`), *Angry* (`15%`), *Surprise* (`12%`), and *Neutral* (`11%`).
   - *Sad* (`54.75%` F1) overlapped most strongly with *Neutral* (`21%`).
4. **Healthy Generalization:** Training accuracy at epoch 64 was `69.99%` vs. `67.33%` validation (`68.42%` test), indicating well-calibrated regularization without severe overfitting.

---

## 5. Explainability (Grad-CAM)
Forward and backward hooks attached to `block4` (`512 × 6 × 6`) produce class-discriminative activation maps upscaled to `192 × 192` RGB overlays. Qualitative inspection across test samples confirms sensible focus patterns:
- **Happy:** Mouth corners and raised cheeks.
- **Disgust:** Wrinkled nose bridge and raised upper lip.
- **Angry:** Central brow/nose tension zone.
- **Surprise:** Both widened eyes and open jaw.

All UI views and API payloads explicitly state that heatmaps depict model attention patterns and do **not** prove the presence of an internal emotion.

---

## 6. Software Architecture & Verification
- **FastAPI Backend (`backend/app/`):** Implements `/health`, `/api/v1/model-info`, `/api/v1/classes`, and `/api/v1/predict` with MIME/magic-byte validation, quality warnings (blur, brightness, contrast, resolution), multi-face OpenCV Haar detection with IoU suppression, thread-safe Grad-CAM inference, and env-configurable CORS.
- **React + Vite + TypeScript + Tailwind Frontend (`frontend/`):** Clean light-theme dashboard with 6 responsive pages (*Dashboard*, *Classifier*, *Results*, *Expression Guide*, *About Model*, *Project Info*).
- **Automated Tests:**
  - `pytest tests/` → **11/11 passed** (ML unit tests + API integration tests covering invalid files, no-face `422`, single-face Grad-CAM, and multi-face detection).
  - Frontend `npm run typecheck` → **0 errors**.
  - Frontend `npm test` (Vitest) → **4/4 passed**.
  - Frontend `npm run build` → clean production bundle (`dist/`).

---

## 7. Ethics, Privacy & Limitations
- Facial expression labels reflect **surface visual appearance** from crowd-sourced web imagery, never true inner feelings, personality, intentions, or mental health.
- No face recognition or personal identity inference is performed.
- Uploaded images are decoded in memory for inference only and are not saved to disk.
- Known limitations include FER2013's `48×48` resolution, watermarks/sketch artifacts, demographic/lighting bias, and Haar Cascade limitations on extreme profile angles.
