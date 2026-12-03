# Skin Lesion Fusion XAI (`skin-lesion-fusion-xai`)

**Uncertainty-Aware Explainable Multimodal Fusion ANN for Real-Time Smartphone-Based Skin Lesion Screening**

An end-to-end research and clinical decision-support prototype trained on the **PAD-UFES-20** smartphone dermoscopy dataset (2,298 images, 1,373 patients, 21 clinical metadata features, 6 diagnostic classes) with **zero patient-level data leakage** (`StratifiedGroupKFold` by `patient_id`).

## Key Architecture & Safety Highlights

- **Lighting-Robust Visual Pipeline:** Shades of Gray (`p=6`) color constancy + frozen `MobileNetV2` (`1280`-dim embeddings) exported to ONNX.
- **Multimodal Dual-Branch Fusion ANN:** Fuses `1280`-dim visual embeddings with `80`-dim encoded clinical metadata (21 symptoms & demographics), trained with Smoothed Weighted Focal Loss (`gamma=2.0`) and `LayerNormalization`.
- **Anti-Hallucination OOD Gatekeeper:** `Subspace Residual (64D PCA Orthogonal Error) + Class-Conditional Cosine Distance` rejects non-skin / out-of-distribution photos before classification (**0.9999 AUROC**, **100.0% non-skin rejection** at 95% ID pass).
- **Uncertainty-Aware Selective Referral:** Vectorized 30-pass **Monte Carlo Dropout** (`fusion_ann_mc.onnx`) computes predictive entropy and confidence, automatically referring uncertain cases to a dermatologist.
- **Explainable AI (XAI):** Global & local `shap.GradientExplainer` (grouped Visual Pattern + 21 clinical features), Multimodal Grad-CAM heatmaps, and real-time single-batch marginal risk attribution on the live web app.

## Experimental Results (Leakage-Free Test Set, N=460)

| Experiment | Balanced Acc | Macro F1 | Macro AUC | Malignant Recall | Malignant AUC | MEL Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp 1: Metadata Only ANN | 0.5241 | 0.5279 | 0.9066 | 0.8945 | 0.9630 | 0.1818 |
| Exp 2: Image Only ANN (Raw) | 0.4317 | 0.4198 | 0.8520 | 0.6376 | 0.8284 | 0.0000 |
| Exp 3: Fusion ANN (Raw + CE) | 0.5978 | 0.6098 | 0.9136 | 0.8807 | 0.9667 | 0.4545 |
| Exp 4: Proposed Fusion ANN (CC + Focal) | 0.5964 | 0.6014 | 0.9096 | 0.8945 | 0.9547 | 0.4545 |
| Exp 5a: MC-Dropout Full Test (100% cov) | 0.5981 | 0.6034 | 0.9138 | 0.8991 | 0.9588 | 0.4545 |
| **Exp 5b: MC-Dropout Selective (49.1% cov)** | **0.7223** | **0.7236** | **0.9331** | **0.8769** | **0.9778** | **0.8333** |

- **OOD Gatekeeper AUROC (Skin vs. CIFAR-10 Non-Skin):** `0.9999` (`100.0%` non-skin rejected @ 95% ID pass)
- **MC-Dropout Calibration ECE:** `0.1070`
- **Total Production ONNX + Config Bundle:** `12 MB`

## Vercel Deployment (24/7 Live Without Colab)

1. Push `weights/` (6 files from Colab Drive `github_weights/`), `app.py`, `public/index.html`, `requirements.txt`, and `vercel.json` to GitHub.
2. Import this repository in **Vercel** (`Framework Preset: FastAPI` or auto-detected).
3. Add Environment Variable in Vercel Project Settings:
   - **Key:** `WEIGHTS_BASE_URL`
   - **Value:** `https://raw.githubusercontent.com/mdjitumia/skin-lesion-fusion-xai/main/weights`
4. Deploy. All inference runs serverless via `onnxruntime` CPU with automatic `/tmp` weight caching.

> **Disclaimer:** This system is a research prototype developed for academic evaluation and clinical decision-support demonstration. It is not a certified medical device and must not replace professional dermatological diagnosis.
