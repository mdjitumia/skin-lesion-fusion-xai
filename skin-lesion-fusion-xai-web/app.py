import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from PIL import Image
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration (Reads GitHub Raw Weights URL from Vercel Environment Variable)
# ---------------------------------------------------------------------------
DEFAULT_WEIGHTS_URL = (
    "https://raw.githubusercontent.com/mdjitumia/skin-lesion-fusion-xai/main/weights"
)
WEIGHTS_BASE_URL = os.environ.get("WEIGHTS_BASE_URL", DEFAULT_WEIGHTS_URL).rstrip("/")
CACHE_DIR = Path(os.environ.get("WEIGHTS_CACHE_DIR", "/tmp/skin_lesion_weights"))

REQUIRED_FILES = [
    "mobilenet_v2_encoder.onnx",
    "fusion_ann_mc.onnx",
    "fusion_ann_det.onnx",
    "preprocessor_config.json",
    "ood_uncertainty_config.json",
    "xai_baseline.json",
]

CLASS_METADATA = {
    "ACK": {
        "name": "Actinic Keratosis",
        "risk_group": "Pre-Cancerous",
        "is_malignant": False,
        "summary": "Sun-induced pre-cancerous lesion that can progress if left untreated.",
    },
    "BCC": {
        "name": "Basal Cell Carcinoma",
        "risk_group": "Malignant (High Risk)",
        "is_malignant": True,
        "summary": "Common skin cancer requiring dermatological evaluation and treatment.",
    },
    "MEL": {
        "name": "Melanoma",
        "risk_group": "Malignant (Critical Risk)",
        "is_malignant": True,
        "summary": "Aggressive skin cancer requiring urgent specialist dermatology referral.",
    },
    "NEV": {
        "name": "Melanocytic Nevus",
        "risk_group": "Benign (Low Risk)",
        "is_malignant": False,
        "summary": "Common benign mole; monitor for ABCD changes over time.",
    },
    "SCC": {
        "name": "Squamous Cell Carcinoma",
        "risk_group": "Malignant (High Risk)",
        "is_malignant": True,
        "summary": "Malignant skin tumor requiring timely clinical biopsy and management.",
    },
    "SEK": {
        "name": "Seborrheic Keratosis",
        "risk_group": "Benign (Low Risk)",
        "is_malignant": False,
        "summary": "Non-cancerous benign skin growth commonly seen with age.",
    },
}

app = FastAPI(
    title="Skin Lesion Fusion XAI API",
    description="Uncertainty-Aware Explainable Multimodal Fusion ANN (ONNX + MC-Dropout + OOD Gatekeeper)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global warm-invocation cache
_STATE: Dict[str, Any] = {"loaded": False}


# ---------------------------------------------------------------------------
# Weight Loader & ONNX Session Cache (Lazy-Loaded & Reused Across Warm Calls)
# ---------------------------------------------------------------------------
def _ensure_file(filename: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = CACHE_DIR / filename
    if target.exists() and target.stat().st_size > 0:
        return target

    # Local dev fallback if weights/ folder exists next to app.py
    local_weights = Path(__file__).parent / "weights" / filename
    if local_weights.exists() and local_weights.stat().st_size > 0:
        return local_weights

    url = f"{WEIGHTS_BASE_URL}/{filename}"
    tmp_path = CACHE_DIR / f"{filename}.part"
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "SkinLesionFusionXAI/1.0"}
        )
        with urllib.request.urlopen(req, timeout=45) as resp, open(tmp_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 256)
                if not chunk:
                    break
                f.write(chunk)
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download {filename} from {url}. "
            f"Verify WEIGHTS_BASE_URL and ensure the GitHub repo is Public. Detail: {exc}"
        ) from exc
    return target


def load_artifacts() -> Dict[str, Any]:
    if _STATE.get("loaded"):
        return _STATE

    t0 = time.perf_counter()
    paths = {fn: _ensure_file(fn) for fn in REQUIRED_FILES}

    with open(paths["preprocessor_config.json"], "r", encoding="utf-8") as f:
        prep_cfg = json.load(f)
    with open(paths["ood_uncertainty_config.json"], "r", encoding="utf-8") as f:
        ood_cfg = json.load(f)
    with open(paths["xai_baseline.json"], "r", encoding="utf-8") as f:
        xai_cfg = json.load(f)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1

    enc_sess = ort.InferenceSession(
        str(paths["mobilenet_v2_encoder.onnx"]),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    mc_sess = ort.InferenceSession(
        str(paths["fusion_ann_mc.onnx"]),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    det_sess = ort.InferenceSession(
        str(paths["fusion_ann_det.onnx"]),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    # Pre-convert OOD & XAI arrays to float32 NumPy for fast inference
    ood_arrays = {
        "pca_mean": np.array(ood_cfg["pca_mean"], dtype=np.float32),
        "pca_components": np.array(ood_cfg["pca_components"], dtype=np.float32),
        "class_centroids": np.array(ood_cfg["class_centroids"], dtype=np.float32),
        "orth_mean": float(ood_cfg["orth_mean"]),
        "orth_std": float(ood_cfg["orth_std"]),
        "cos_mean": float(ood_cfg["cos_mean"]),
        "cos_std": float(ood_cfg["cos_std"]),
        "ood_threshold": float(ood_cfg["ood_threshold"]),
        "entropy_threshold": float(ood_cfg["entropy_threshold"]),
        "conf_threshold": float(ood_cfg["conf_threshold"]),
    }

    xai_arrays = {
        "mean_img": np.array(xai_cfg["mean_img_embedding"], dtype=np.float32),
        "mean_meta": np.array(xai_cfg["mean_meta_vector"], dtype=np.float32),
        "malignant_classes": xai_cfg.get("malignant_classes", ["BCC", "MEL", "SCC"]),
    }

    # Resolve ONNX input names dynamically to prevent suffix mismatches
    mc_in_names = [i.name for i in mc_sess.get_inputs()]
    det_in_names = [i.name for i in det_sess.get_inputs()]
    mc_img_key = next((n for n in mc_in_names if "img" in n.lower()), mc_in_names[0])
    mc_meta_key = next((n for n in mc_in_names if "meta" in n.lower()), mc_in_names[1])
    det_img_key = next((n for n in det_in_names if "img" in n.lower()), det_in_names[0])
    det_meta_key = next((n for n in det_in_names if "meta" in n.lower()), det_in_names[1])

    _STATE.update(
        {
            "loaded": True,
            "load_ms": round((time.perf_counter() - t0) * 1000, 1),
            "prep_cfg": prep_cfg,
            "ood_cfg": ood_cfg,
            "ood": ood_arrays,
            "xai": xai_arrays,
            "enc_sess": enc_sess,
            "enc_in_name": enc_sess.get_inputs()[0].name,
            "mc_sess": mc_sess,
            "mc_img_key": mc_img_key,
            "mc_meta_key": mc_meta_key,
            "det_sess": det_sess,
            "det_img_key": det_img_key,
            "det_meta_key": det_meta_key,
        }
    )
    return _STATE


# ---------------------------------------------------------------------------
# Pure-NumPy + Pillow Preprocessing (Zero OpenCV Dependency -> Fast Cold Start)
# ---------------------------------------------------------------------------
def decode_and_resize_image(image_base64: str, img_size: int = 224) -> np.ndarray:
    if "," in image_base64:
        image_base64 = image_base64.split(",", 1)[1]
    try:
        raw_bytes = base64.b64decode(image_base64)
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image payload: {exc}") from exc

    # BOX/BILINEAR matches cv2.INTER_AREA closely for downsampling
    resample = (
        Image.Resampling.BOX if (img.width > img_size or img.height > img_size) else Image.Resampling.BICUBIC
    )
    img_resized = img.resize((img_size, img_size), resample=resample)
    return np.asarray(img_resized, dtype=np.uint8)


def compute_blur_score_numpy(img_rgb: np.ndarray) -> float:
    """3x3 discrete Laplacian variance matching cv2.Laplacian(gray, CV_64F).var()."""
    gray = (
        0.299 * img_rgb[:, :, 0].astype(np.float64)
        + 0.587 * img_rgb[:, :, 1].astype(np.float64)
        + 0.114 * img_rgb[:, :, 2].astype(np.float64)
    )
    lap = (
        gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def shades_of_gray(img_rgb: np.ndarray, power: int = 6) -> np.ndarray:
    img = img_rgb.astype(np.float32)
    eps = 1e-6
    illum = np.power(np.mean(np.power(img, power), axis=(0, 1)), 1.0 / power)
    illum = illum / (np.linalg.norm(illum) / np.sqrt(3.0) + eps)
    corrected = img / (illum + eps)
    return np.clip(corrected, 0.0, 255.0).astype(np.uint8)


def mobilenet_v2_preprocess(img_rgb: np.ndarray) -> np.ndarray:
    """Exact tf.keras.applications.mobilenet_v2.preprocess_input: [0,255] -> [-1,1]."""
    arr = (img_rgb.astype(np.float32) / 127.5) - 1.0
    return np.expand_dims(arr, axis=0)


def compute_ood_score(embedding_1d: np.ndarray, ood: Dict[str, Any]) -> Dict[str, float]:
    z = embedding_1d / (np.linalg.norm(embedding_1d) + 1e-8)
    z_centered = z - ood["pca_mean"]
    w = ood["pca_components"]
    z_proj = (z_centered @ w.T) @ w
    orth_err = float(np.linalg.norm(z_centered - z_proj))
    cos_dist = float(1.0 - np.max(z @ ood["class_centroids"].T))
    score = ((orth_err - ood["orth_mean"]) / ood["orth_std"]) + (
        (cos_dist - ood["cos_mean"]) / ood["cos_std"]
    )
    return {
        "ood_score": round(score, 4),
        "ood_threshold": round(ood["ood_threshold"], 4),
        "orth_error": round(orth_err, 4),
        "cosine_distance": round(cos_dist, 4),
    }


def encode_metadata_single(
    raw_meta: Dict[str, Any], prep_cfg: Dict[str, Any]
) -> np.ndarray:
    num_cols: List[str] = prep_cfg["num_cols"]
    cat_cols: List[str] = prep_cfg["cat_cols"]
    num_medians: Dict[str, float] = prep_cfg["num_medians"]
    scaler_mean = np.array(prep_cfg["scaler_mean"], dtype=np.float32)
    scaler_scale = np.array(prep_cfg["scaler_scale"], dtype=np.float32)
    cat_categories: Dict[str, List[str]] = prep_cfg["cat_categories"]

    num_vals = []
    for c in num_cols:
        val = raw_meta.get(c, None)
        if val is None or str(val).strip() == "":
            num_vals.append(float(num_medians[c]))
        else:
            try:
                num_vals.append(float(val))
            except ValueError:
                num_vals.append(float(num_medians[c]))

    num_arr = (np.array(num_vals, dtype=np.float32) - scaler_mean) / (scaler_scale + 1e-8)

    ohe_parts = []
    for c in cat_cols:
        cats = cat_categories[c]
        raw_val = raw_meta.get(c, "UNK")
        if raw_val is None or str(raw_val).strip() == "":
            clean_val = "UNK"
        else:
            clean_val = str(raw_val).strip().upper()
            # Map common UI strings cleanly if boolean-encoded in PAD-UFES-20
            if clean_val in {"YES", "1"} and "TRUE" in cats:
                clean_val = "TRUE"
            elif clean_val in {"NO", "0"} and "FALSE" in cats:
                clean_val = "FALSE"
        if clean_val not in cats:
            clean_val = "UNK" if "UNK" in cats else cats[0]
        vec = np.zeros(len(cats), dtype=np.float32)
        vec[cats.index(clean_val)] = 1.0
        ohe_parts.append(vec)

    return np.concatenate([num_arr] + ohe_parts).astype(np.float32)


def compute_realtime_xai(
    emb_1d: np.ndarray,
    meta_1d: np.ndarray,
    raw_meta: Dict[str, Any],
    state: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """
    Single-batch marginal risk attribution via fusion_ann_det.onnx (~3ms):
    Measures how much Visual Pattern + each of the 21 clinical features shifts
    combined Malignant Risk P(BCC + MEL + SCC) relative to training baseline.
    """
    prep_cfg = state["prep_cfg"]
    xai = state["xai"]
    classes = prep_cfg["classes"]
    mal_idx = [classes.index(c) for c in xai["malignant_classes"] if c in classes]

    num_cols: List[str] = prep_cfg["num_cols"]
    cat_cols: List[str] = prep_cfg["cat_cols"]
    meta_names: List[str] = prep_cfg["meta_feature_names"]

    mean_img = xai["mean_img"]
    mean_meta = xai["mean_meta"]

    # Row 0: Full patient input
    # Row 1: Visual ablated (replaced with dataset mean embedding)
    # Rows 2..22: Each individual clinical feature ablated to training mean
    img_batch = [emb_1d, mean_img]
    meta_batch = [meta_1d, meta_1d]
    labels = [("Visual Lesion Pattern", "Smartphone Dermoscopy")]

    for idx_c, col in enumerate(num_cols):
        m_copy = meta_1d.copy()
        m_copy[idx_c] = mean_meta[idx_c]
        img_batch.append(emb_1d)
        meta_batch.append(m_copy)
        disp_val = raw_meta.get(col)
        val_str = f"{disp_val}" if disp_val not in (None, "") else f"Default ({prep_cfg['num_medians'][col]:.0f})"
        labels.append((col.replace("_", " ").title(), val_str))

    for col in cat_cols:
        col_indices = [i for i, name in enumerate(meta_names) if name.startswith(f"{col}_")]
        if not col_indices:
            continue
        m_copy = meta_1d.copy()
        m_copy[col_indices] = mean_meta[col_indices]
        img_batch.append(emb_1d)
        meta_batch.append(m_copy)
        val_str = str(raw_meta.get(col, "UNK") or "UNK").upper()
        labels.append((col.replace("_", " ").title(), val_str))

    X_i = np.stack(img_batch, axis=0).astype(np.float32)
    X_m = np.stack(meta_batch, axis=0).astype(np.float32)

    probs_batch = state["det_sess"].run(
        None, {state["det_img_key"]: X_i, state["det_meta_key"]: X_m}
    )[0]
    mal_risks = probs_batch[:, mal_idx].sum(axis=1)
    full_risk = float(mal_risks[0])

    attributions = []
    for k, (feat_label, feat_val) in enumerate(labels, start=1):
        delta = full_risk - float(mal_risks[k])
        attributions.append(
            {
                "feature": feat_label,
                "value": feat_val,
                "impact_pct": round(delta * 100.0, 2),
                "direction": "increases_risk" if delta >= 0 else "decreases_risk",
            }
        )

    attributions.sort(key=lambda item: abs(item["impact_pct"]), reverse=True)
    return attributions[:10]


# ---------------------------------------------------------------------------
# Request Schema & Routes
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    image_base64: str
    metadata: Dict[str, Any] = {}
    strict_blur_check: bool = True


@app.get("/", include_in_schema=False)
def root_page():
    index_path = Path(__file__).parent / "public" / "index.html"
    if index_path.exists():
        return FileResponse(index_path)
    return HTMLResponse("<h1>Skin Lesion Fusion XAI API is running. Visit /docs or /api/health.</h1>")


@app.get("/api/health")
def health_check():
    try:
        state = load_artifacts()
        return {
            "status": "ok",
            "weights_source": WEIGHTS_BASE_URL,
            "load_ms": state["load_ms"],
            "classes": state["prep_cfg"]["classes"],
            "ood_auroc": state["ood_cfg"].get("ood_auroc_cifar10"),
            "ece_score": state["ood_cfg"].get("ece_score"),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/api/schema")
def get_schema():
    state = load_artifacts()
    prep = state["prep_cfg"]
    return {
        "classes": prep["classes"],
        "num_cols": prep["num_cols"],
        "cat_cols": prep["cat_cols"],
        "num_medians": prep["num_medians"],
        "cat_categories": prep["cat_categories"],
        "blur_threshold_p5": prep.get("blur_threshold_p5", 25.1),
        "ood_threshold": state["ood"]["ood_threshold"],
        "entropy_threshold": state["ood"]["entropy_threshold"],
        "conf_threshold": state["ood"]["conf_threshold"],
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    t_start = time.perf_counter()
    state = load_artifacts()
    prep_cfg = state["prep_cfg"]
    ood = state["ood"]
    classes = prep_cfg["classes"]

    # 1. Decode image & check sharpness (Blur Gatekeeper)
    img_rgb = decode_and_resize_image(req.image_base64, prep_cfg.get("img_size", 224))
    blur_score = compute_blur_score_numpy(img_rgb)
    blur_p5 = float(prep_cfg.get("blur_threshold_p5", 25.1))
    blur_warning = blur_score < blur_p5

    if req.strict_blur_check and blur_score < 10.0:
        return {
            "status": "REJECTED_BLUR",
            "triage_status": "REJECTED_BLUR",
            "headline": "Image Too Blurry for Reliable Screening",
            "recommendation": "Hold the smartphone steady in good lighting, tap to focus on the lesion, and retake the photo.",
            "safety": {
                "blur_score": round(blur_score, 2),
                "blur_threshold": round(blur_p5, 2),
                "blur_warning": True,
                "ood_rejected": False,
            },
            "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
        }

    # 2. Color Constancy + Frozen MobileNetV2 ONNX Embedding
    img_cc = shades_of_gray(img_rgb, power=6)
    enc_input = mobilenet_v2_preprocess(img_cc)
    emb = state["enc_sess"].run(None, {state["enc_in_name"]: enc_input})[0]  # (1, 1280)
    emb_1d = emb[0].astype(np.float32)

    # 3. Anti-Hallucination OOD Gatekeeper (Subspace Residual + Cosine Distance)
    ood_info = compute_ood_score(emb_1d, ood)
    if ood_info["ood_score"] > ood["ood_threshold"]:
        return {
            "status": "REJECTED_OOD",
            "triage_status": "REJECTED_OOD",
            "headline": "Non-Skin or Out-of-Distribution Photo Detected",
            "recommendation": (
                "The safety gatekeeper detected that this image does not match clinical skin lesion "
                "patterns. To prevent AI hallucination, no diagnosis was generated. Please upload a "
                "clear close-up photo of the skin lesion."
            ),
            "safety": {
                "blur_score": round(blur_score, 2),
                "blur_threshold": round(blur_p5, 2),
                "blur_warning": blur_warning,
                "ood_rejected": True,
                **ood_info,
            },
            "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
        }

    # 4. Encode Clinical Metadata (21 Features -> 80-dim)
    meta_1d = encode_metadata_single(req.metadata, prep_cfg)

    # 5. Vectorized 30-Pass MC-Dropout Fusion ANN Inference
    mc_passes = 30
    img_30 = np.repeat(emb_1d[np.newaxis, :], mc_passes, axis=0)
    meta_30 = np.repeat(meta_1d[np.newaxis, :], mc_passes, axis=0)
    probs_30 = state["mc_sess"].run(
        None, {state["mc_img_key"]: img_30, state["mc_meta_key"]: meta_30}
    )[0]

    mean_probs = probs_30.mean(axis=0)
    std_probs = probs_30.std(axis=0)
    entropy = float(-np.sum(mean_probs * np.log(np.clip(mean_probs, 1e-7, 1.0))))
    top_idx = int(np.argmax(mean_probs))
    top_code = classes[top_idx]
    max_conf = float(mean_probs[top_idx])

    mal_indices = [classes.index(c) for c in ["BCC", "MEL", "SCC"] if c in classes]
    malignant_risk = float(mean_probs[mal_indices].sum())
    is_uncertain = (max_conf < ood["conf_threshold"]) or (entropy > ood["entropy_threshold"])

    if is_uncertain:
        triage_status = "UNCERTAIN_REFER"
        headline = "Uncertain Case — Dermatologist Referral Recommended"
        recommendation = (
            "Monte Carlo Dropout detected elevated model uncertainty. Rather than forcing a low-confidence "
            "label, this case is flagged for in-person clinical evaluation by a dermatologist."
        )
    elif malignant_risk >= 0.45 or top_code in {"BCC", "MEL", "SCC"}:
        triage_status = "HIGH_RISK_MALIGNANT"
        headline = f"High-Risk Screening Alert: {CLASS_METADATA[top_code]['name']} ({top_code})"
        recommendation = (
            "Elevated malignancy probability detected. Please schedule an urgent in-person "
            "dermatological examination and dermoscopy evaluation."
        )
    elif top_code == "ACK":
        triage_status = "MODERATE_PRECANCEROUS"
        headline = f"Moderate Risk (Pre-Cancerous): {CLASS_METADATA[top_code]['name']} ({top_code})"
        recommendation = (
            "Pre-cancerous features detected. Consult a dermatologist for routine evaluation and sun-protection advice."
        )
    else:
        triage_status = "LOW_RISK_BENIGN"
        headline = f"Low-Risk Screening Result: {CLASS_METADATA[top_code]['name']} ({top_code})"
        recommendation = (
            "Features align with a benign lesion, but continue monitoring for any changes in size, "
            "shape, color, or bleeding, and seek medical advice if concerned."
        )

    # 6. Real-Time XAI Feature Attribution (Visual + 21 Clinical Features)
    xai_factors = compute_realtime_xai(emb_1d, meta_1d, req.metadata, state)

    predictions = []
    for i, code in enumerate(classes):
        info = CLASS_METADATA.get(code, {"name": code, "risk_group": "Unknown", "is_malignant": False, "summary": ""})
        predictions.append(
            {
                "code": code,
                "name": info["name"],
                "risk_group": info["risk_group"],
                "is_malignant": info["is_malignant"],
                "summary": info["summary"],
                "probability_pct": round(float(mean_probs[i]) * 100.0, 2),
                "mc_std_pct": round(float(std_probs[i]) * 100.0, 2),
            }
        )
    predictions.sort(key=lambda p: p["probability_pct"], reverse=True)

    return {
        "status": "OK",
        "triage_status": triage_status,
        "headline": headline,
        "recommendation": recommendation,
        "top_prediction": {
            "code": top_code,
            "name": CLASS_METADATA[top_code]["name"],
            "confidence_pct": round(max_conf * 100.0, 2),
            "mc_std_pct": round(float(std_probs[top_idx]) * 100.0, 2),
        },
        "malignant_risk_pct": round(malignant_risk * 100.0, 2),
        "predictions": predictions,
        "safety": {
            "blur_score": round(blur_score, 2),
            "blur_threshold": round(blur_p5, 2),
            "blur_warning": blur_warning,
            "ood_rejected": False,
            **ood_info,
            "predictive_entropy": round(entropy, 4),
            "entropy_threshold": round(ood["entropy_threshold"], 4),
            "conf_threshold_pct": round(ood["conf_threshold"] * 100.0, 1),
            "is_uncertain": is_uncertain,
            "mc_passes": mc_passes,
        },
        "xai_attributions": xai_factors,
        "latency_ms": round((time.perf_counter() - t_start) * 1000, 1),
    }
