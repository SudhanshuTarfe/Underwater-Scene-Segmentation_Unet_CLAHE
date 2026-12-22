import base64
import io
from pathlib import Path
from typing import Dict, Any

import cv2
import keras
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "suim_resunet_v8.keras"

# Matches your frontend's 8 SUIM classes (0..7)
SUIM_CLASSES = [
    {"id": 0, "code": "bw", "label": "0: BW (Background)", "rgb": (0, 0, 0)},
    {"id": 1, "code": "hd", "label": "1: HD (Human divers)", "rgb": (0, 0, 255)},
    {"id": 2, "code": "pf", "label": "2: PF (Aquatic plants)", "rgb": (0, 255, 0)},
    {"id": 3, "code": "wr", "label": "3: WR (Wrecks/ruins)", "rgb": (0, 255, 255)},
    {"id": 4, "code": "ro", "label": "4: RO (Robots)", "rgb": (255, 0, 0)},
    {"id": 5, "code": "ri", "label": "5: RI (Reefs/inverts)", "rgb": (255, 0, 255)},
    {"id": 6, "code": "fv", "label": "6: FV (Fish/vertebrates)", "rgb": (255, 255, 0)},
    {"id": 7, "code": "sr", "label": "7: SR (Sea-floor/rocks)", "rgb": (255, 255, 255)},
]

app = FastAPI(title="BenthicSight Inference API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://benthsight.netlify.app"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def load_model() -> None:
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError(f"Model file not found at {MODEL_PATH}")
    model = keras.saving.load_model(MODEL_PATH, compile=False)


def enhance_clahe_rgb(rgb: np.ndarray, clip_limit: float = 2.5, tile_grid: tuple[int, int] = (8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    l_enhanced = clahe.apply(l_channel)
    merged = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def predict_segmentation(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      pred_class_map: (256, 256) uint8 class indices 0..7
      max_prob_map:   (256, 256) float32 max softmax probability per pixel
    """
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_LINEAR)
    inp = resized.astype(np.float32) / 255.0
    inp = np.expand_dims(inp, axis=0)  # (1, 256, 256, 3)

    probs = model.predict(inp, verbose=0)[0]  # (256, 256, 8)
    pred_class_map = np.argmax(probs, axis=-1).astype(np.uint8)
    max_prob_map = np.max(probs, axis=-1).astype(np.float32)
    return pred_class_map, max_prob_map


def class_map_to_rgba_png_base64(class_map: np.ndarray, target_wh: tuple[int, int]) -> str:
    """Renders an RGBA PNG where each class gets its SUIM RGB color and non-zero alpha."""
    h, w = class_map.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)

    for cls in SUIM_CLASSES:
        mask = class_map == cls["id"]
        if np.any(mask):
            rgba[mask, 0:3] = cls["rgb"]
            rgba[mask, 3] = 220

    resized_rgba = cv2.resize(rgba, target_wh, interpolation=cv2.INTER_NEAREST)
    pil_img = Image.fromarray(resized_rgba, mode="RGBA")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def rgb_to_jpeg_base64(rgb: np.ndarray, quality: int = 90) -> str:
    pil_img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def compute_stats(pred_map: np.ndarray, prob_map: np.ndarray) -> Dict[str, Any]:
    total_pixels = float(pred_map.size)
    mean_conf = float(np.mean(prob_map) * 100.0)
    per_class = {}
    for cls in SUIM_CLASSES:
        count = int(np.sum(pred_map == cls["id"]))
        per_class[cls["code"]] = {
            "pixels": count,
            "percent": round((count / total_pixels) * 100.0, 2),
        }
    return {
        "mean_confidence": round(mean_conf, 1),
        "classes": per_class,
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "model_loaded": model is not None, "model_file": MODEL_PATH.name}


@app.post("/api/segment")
async def segment_frame(file: UploadFile = File(...)) -> Dict[str, Any]:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    raw_bytes = await file.read()
    if len(raw_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MB limit.")

    try:
        pil_image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image data: {exc}") from exc

    orig_rgb = np.array(pil_image, dtype=np.uint8)
    orig_h, orig_w, _ = orig_rgb.shape

    enh_rgb = enhance_clahe_rgb(orig_rgb)

    orig_pred, orig_prob = predict_segmentation(orig_rgb)
    enh_pred, enh_prob = predict_segmentation(enh_rgb)

    orig_stats = compute_stats(orig_pred, orig_prob)
    enh_stats = compute_stats(enh_pred, enh_prob)
    conf_delta = round(enh_stats["mean_confidence"] - orig_stats["mean_confidence"], 1)

    return {
        "filename": file.filename or "uploaded_frame.jpg",
        "dimensions": {"width": orig_w, "height": orig_h},
        "enhanced_image": rgb_to_jpeg_base64(enh_rgb),
        "masks": {
            "original": class_map_to_rgba_png_base64(orig_pred, (orig_w, orig_h)),
            "enhanced": class_map_to_rgba_png_base64(enh_pred, (orig_w, orig_h)),
        },
        "metrics": {
            "orig_confidence": orig_stats["mean_confidence"],
            "enh_confidence": enh_stats["mean_confidence"],
            "confidence_gain": conf_delta,
        },
        "class_coverage": {
            "original": orig_stats["classes"],
            "enhanced": enh_stats["classes"],
        },
    }


# Mount frontend AFTER all API routes so /health and /api/segment always match first
app.mount("/", StaticFiles(directory=str(BASE_DIR / "frontend"), html=True), name="frontend")