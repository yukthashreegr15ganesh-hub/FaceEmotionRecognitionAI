# Face Emotion Recognition AI (Project #37)

An end-to-end, open-source deep learning application that detects human faces and classifies facial expressions into seven canonical **FER2013** categories using a custom **PyTorch Convolutional Neural Network (`EmotionCNN`)**, **Grad-CAM** visual explanations, a **FastAPI** backend, and a responsive **React + Vite + TypeScript + Tailwind CSS** dashboard.

> **Responsible-Use Notice:** This application classifies surface visual facial expression categories based on FER2013 pixel patterns only. It **does not** identify individuals and **does not** measure a person's true internal feelings, mood, personality, intentions, or mental health.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Objectives](#objectives)
3. [Dataset Details & Source](#dataset-details--source)
4. [Project Architecture](#project-architecture)
5. [Custom CNN Architecture](#custom-cnn-architecture)
6. [Installation](#installation)
7. [Dataset Setup & Preparation](#dataset-setup--preparation)
8. [Model Training & Evaluation](#model-training--evaluation)
9. [Evaluation Results](#evaluation-results)
10. [Running Backend & Frontend](#running-backend--frontend)
11. [API Documentation](#api-documentation)
12. [Testing](#testing)
13. [Limitations & Future Improvements](#limitations--future-improvements)

---

## Problem Statement
Facial expression classification from unconstrained, low-resolution grayscale images is a challenging computer vision problem due to subtle inter-class visual overlap (e.g., *Fear* vs. *Surprise*, *Sad* vs. *Neutral*), severe class imbalance (nearly 20× fewer *Disgust* samples than *Happy*), lighting variation, occlusions, and crowd-sourced label noise.

## Objectives
- Acquire and audit the canonical **FER2013** dataset with strict duplicate-leakage prevention across train, validation, and test splits.
- Build and train a **custom, compact PyTorch CNN** from scratch (no paid APIs or oversized backbones).
- Evaluate honestly on a held-out deduplicated test split using accuracy, macro/weighted F1, precision, recall, confusion matrices, and learning curves.
- Provide **Grad-CAM** heatmaps for transparent visual explanations of model attention.
- Serve real-time multi-face inference via **FastAPI** and visualize results in a clean, light-theme **React + TypeScript + Tailwind** web dashboard.

---

## Dataset Details & Source
- **Dataset:** FER2013 (*ICML 2013 Challenges in Representation Learning: Facial Expression Recognition Challenge*, Goodfellow et al., 2013)
- **Public Mirror Used:** [`AutumnQiu/fer2013`](https://huggingface.co/datasets/AutumnQiu/fer2013) (canonical train/valid/test parquet splits)
- **Format:** 48 × 48 pixels, grayscale (`L` mode), 7 classes:
  `Angry (0)`, `Disgust (1)`, `Fear (2)`, `Happy (3)`, `Sad (4)`, `Surprise (5)`, `Neutral (6)`
- **Raw Total:** **35,887** images (`28,709` train / `3,589` val / `3,589` test)
- **Data Integrity & Leakage Removal:** Exact MD5 hash auditing found **0 missing cells**, **0 corrupted images**, and exact duplicate overlaps across splits (**703** train images overlapping val/test, **46** val images overlapping test, plus internal duplicates). After deduplication:
  - **Train:** `26,942` unique images
  - **Validation:** `3,520` unique images
  - **Test:** `3,572` unique images
  - **Clean Total:** **34,034** unique, leakage-free images
- **Normalization (computed strictly on train split):** `mean = 0.505199`, `std = 0.254684`
- **Class Imbalance (train):** **19.97×** (`Happy`: 7,031 vs. `Disgust`: 352)

![FER2013 Class Distribution](reports/figures/class_distribution.png)

![FER2013 Training Samples](reports/figures/sample_images.png)

---

## Project Architecture

```text
FaceEmotionRecognitionAI/
├── dataset/
│   ├── raw/                     # Downloaded FER2013 parquet splits (gitignored)
│   ├── processed/               # Deduplicated train/val/test .npz & dataset_stats.json
│   └── README.md
├── ml/
│   ├── data_loader.py           # PyTorch Dataset & DataLoader builders
│   ├── preprocessing.py         # Grayscale conversion, normalization, train-only augmentations
│   ├── prepare_dataset.py       # Auditing, MD5 deduplication, plotting, split creation
│   ├── model.py                 # Custom 4-block EmotionCNN (4.82M params)
│   ├── gradcam.py               # Grad-CAM hooks, heatmap overlay, base64 encoding
│   ├── train.py                 # GPU/CPU training loop, AMP, AdamW, CosineAnnealingLR, early stopping
│   ├── evaluate.py              # Held-out test evaluation & figure generation
│   ├── predict.py               # Standalone CLI inference script
│   └── utils.py                 # Paths, seeding, device detection, class weights
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app, CORS, Swagger docs, routes
│   │   ├── model_service.py     # Thread-safe model & Grad-CAM inference service
│   │   ├── face_detector.py     # OpenCV Haar Cascade multi-face detector + annotation
│   │   ├── image_validator.py   # MIME, magic bytes, size, resolution & quality checks
│   │   └── schemas.py           # Pydantic v2 response models
│   ├── models/
│   │   └── best_emotion_cnn.pth # Trained PyTorch checkpoint (18.42 MB)
│   ├── requirements.txt
│   └── README.md
├── frontend/
│   ├── src/                     # React + TypeScript pages, API client, context, tests
│   ├── public/figures/          # Evaluation charts served inside About Model page
│   ├── package.json
│   └── README.md
├── reports/
│   ├── figures/                 # Genuine Matplotlib/Seaborn plots & Grad-CAM samples
│   └── model_metrics/           # model_metadata.json, test_metrics.json, training_history.json
├── tests/
│   ├── test_ml.py               # Unit tests for CNN, preprocessing, Grad-CAM, weights
│   └── test_api.py              # FastAPI integration tests (single, multi-face, errors)
├── docs/
│   └── PROJECT_REPORT.md        # Detailed academic-style project report
├── .gitignore
├── requirements.txt
└── render.yaml
```

---

## Custom CNN Architecture (`EmotionCNN-v1`)

A compact 4-stage VGG-style convolutional network designed from scratch for `1 × 48 × 48` grayscale face crops (**4,819,527** trainable parameters; **18.42 MB** checkpoint):

| Stage | Output Shape | Details |
| :--- | :--- | :--- |
| Input | `1 × 48 × 48` | Normalized grayscale face crop |
| Block 1 | `64 × 24 × 24` | 2× (`Conv 3×3` + `BN` + `ReLU`), `MaxPool 2×2`, `Dropout2d(0.15)` |
| Block 2 | `128 × 12 × 12` | 2× (`Conv 3×3` + `BN` + `ReLU`), `MaxPool 2×2`, `Dropout2d(0.20)` |
| Block 3 | `256 × 6 × 6` | 2× (`Conv 3×3` + `BN` + `ReLU`), `MaxPool 2×2`, `Dropout2d(0.25)` |
| Block 4 (Grad-CAM) | `512 × 6 × 6` | 2× (`Conv 3×3` + `BN` + `ReLU`); no pooling to keep `6×6` spatial resolution |
| Global Avg Pool | `512` | `AdaptiveAvgPool2d(1×1)` → `Flatten` |
| Classifier Head | `7` | `Dropout(0.45)` → `Linear(512→256)` + `BN` + `ReLU` → `Dropout(0.35)` → `Linear(256→7)` |

---

## Installation

### Python Environment
```bash
python -m venv --system-site-packages .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(Optional GPU acceleration on Windows CUDA 12.4)*:
```bash
pip install --no-deps --ignore-installed torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
```

### Frontend Dependencies
```bash
cd frontend
npm install
```

---

## Dataset Setup & Preparation
Download the three canonical parquet files from `AutumnQiu/fer2013` into `dataset/raw/`, then run:
```bash
python -m ml.prepare_dataset
```
*(Alternatively, download `fer2013.csv` manually from Kaggle after authenticating.)*

---

## Model Training & Evaluation
```bash
# Train custom CNN (auto-detects CUDA GPU or falls back to CPU)
python -m ml.train --epochs 65 --batch-size 64 --lr 1e-3 --weight-decay 1e-2 --patience 14 --label-smoothing 0.05 --class-weight-damp 0.35

# Evaluate best validation checkpoint on held-out test set & generate plots
python -m ml.evaluate

# Standalone single-image prediction
python -m ml.predict path/to/face.jpg --gradcam-out gradcam_overlay.png
```

---

## Evaluation Results

Trained on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`torch 2.5.1+cu124`, AMP, seed `42`, best checkpoint at **epoch 64/65**, best val accuracy **67.33%**).

### Overall Held-Out Test Set (`3,572` Unique, Leakage-Free Images)
- **Test Accuracy:** **68.42%**
- **Macro Precision:** **65.97%** | **Macro Recall:** **66.38%** | **Macro F1:** **65.93%**
- **Weighted Precision:** **68.09%** | **Weighted Recall:** **68.42%** | **Weighted F1:** **67.99%**

### Per-Class Test Performance
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| Angry | 0.5984 | 0.6242 | 0.6111 | 487 |
| Disgust | 0.6316 | 0.6545 | 0.6429 | 55 |
| Fear | 0.5661 | 0.4092 | 0.4750 | 523 |
| Happy | 0.8875 | 0.8895 | 0.8885 | 878 |
| Sad | 0.5493 | 0.5456 | 0.5475 | 592 |
| Surprise | 0.7518 | 0.7810 | 0.7661 | 411 |
| Neutral | 0.6335 | 0.7428 | 0.6838 | 626 |

![Training and Validation Curves](reports/figures/training_curves.png)

![Normalized Confusion Matrix](reports/figures/confusion_matrix_normalized.png)

![Per-Class Metrics](reports/figures/per_class_metrics.png)

![Grad-CAM Visual Explanations](reports/figures/gradcam_samples.png)

---

## Running Backend & Frontend

### 1. FastAPI Backend
```bash
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- API Base URL: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`
- ReDoc: `http://127.0.0.1:8000/redoc`

### 2. React Frontend
```bash
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```
- Web Dashboard: `http://127.0.0.1:5173`

---

## API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Readiness check, model load state, compute device |
| `GET` | `/api/v1/model-info` | Architecture summary, normalization, training config, actual test metrics |
| `GET` | `/api/v1/classes` | Seven expression classes, visual cues, educational disclaimers |
| `POST` | `/api/v1/predict` | Upload image (`file`, optional `include_gradcam=true`). Returns per-face bounding box, predicted expression, confidence, top-3 predictions, full probabilities, annotated preview, quality warnings, and Grad-CAM data URIs |

Error handling includes `400` (invalid/corrupted file or unsupported format), `413` (oversized upload), `422` (no detectable face), and `503` (model unavailable).

---

## Testing
```bash
# Backend & ML pytest suite (11 tests)
.\.venv\Scripts\python.exe -m pytest tests/ -v

# Frontend checks
cd frontend
npm run typecheck
npm test
npm run build
```

---

## Limitations & Future Improvements
- **Dataset Noise & Resolution:** FER2013 images are `48×48` grayscale scraped from the web (containing occasional watermarks, sketches, and ambiguous human labels; reported human agreement is ~65–68%).
- **Class Overlap:** *Fear* (`47.50%` F1) and *Sad* (`54.75%` F1) overlap heavily with *Neutral*, *Angry*, and *Surprise*.
- **Face Detector:** OpenCV Haar Cascades are fast and offline-ready, but best suited for frontal, well-lit faces.
- **Future Work:** Evaluate perceptual deduplication, add optional modern DNN/YuNet face detector for angled faces, experiment with residual/SE attention blocks and Mixup/CutMix, and export ONNX for ultra-lightweight CPU deployment.

---

## Author & Attribution
- **Portfolio Author / GitHub:** `yukthashreegr15ganesh-hub`
- **Dataset:** Goodfellow et al., *Challenges in Representation Learning: A Report on Three Machine Learning Contests*, ICML 2013 (FER2013) via `AutumnQiu/fer2013`.
