# FER2013 Dataset Documentation

## Overview
This project uses the canonical **FER2013 (Facial Expression Recognition 2013)** dataset introduced in the *ICML 2013 Challenges in Representation Learning* (Goodfellow et al., 2013).

- **Categories (7)**: `0: Angry`, `1: Disgust`, `2: Fear`, `3: Happy`, `4: Sad`, `5: Surprise`, `6: Neutral`
- **Image Format**: 48 × 48 pixels, single-channel grayscale
- **Original Split Size**: 28,709 train / 3,589 validation (PublicTest) / 3,589 test (PrivateTest) = **35,887 total images**

## Acquisition
The raw parquet splits are downloaded programmatically from the public Hugging Face mirror:
- Repository: `AutumnQiu/fer2013`
- Files used: `data/train-00000-of-00001.parquet`, `data/valid-00000-of-00001.parquet`, `data/test-00000-of-00001.parquet`

Alternatively, you can download `fer2013.csv` manually from Kaggle (`msambare/fer2013` or the original ICML 2013 challenge) after authenticating with a Kaggle account.

## Preparation & Leakage Prevention
Run from the project root:

```bash
python -m ml.prepare_dataset
```

This script:
1. Validates image shapes, grayscale mode, labels, and checks for missing/corrupted rows.
2. Detects exact duplicate images using MD5 byte hashes:
   - Removes duplicates within `test` and `val`.
   - Removes any image from `val` that also appears in `test`.
   - Removes any image from `train` that also appears in `val` or `test`.
3. Computes pixel normalization (`mean` and `std`) strictly on the cleaned training split.
4. Saves compressed arrays in `dataset/processed/{train,val,test}.npz` and full statistics in `dataset/processed/dataset_stats.json`.
5. Saves visual inspection figures in `reports/figures/class_distribution.png` and `reports/figures/sample_images.png`.

## Licensing & Limitations
- **Licensing**: Provided for academic, educational, and research purposes consistent with the original ICML 2013 / Kaggle challenge dataset terms.
- **Known Limitations**:
  - Severe class imbalance (`Disgust` has far fewer images than `Happy`).
  - Low spatial resolution (48 × 48 grayscale) limits fine-grained muscle cue visibility.
  - Crowd-sourced/web-scraped labels contain measurable label noise and ambiguity (e.g., `Fear` vs. `Surprise`, `Sad` vs. `Neutral`). Human agreement on FER2013 is often estimated around ~65%–68%.
  - Images may exhibit demographic, lighting, pose, and occlusion biases.
  - Facial expression categories describe visual appearance patterns only and **do not** measure a person's true internal feelings, personality, intentions, or mental health.
