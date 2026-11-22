"""Aperture: face-crop emotion scoring for the MIT capstone."""

from __future__ import annotations

import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "Facial_emotion_images"
MODELS = ROOT / "models"
STATIC = Path(__file__).resolve().parent / "static"
LABELS = ("happy", "sad", "neutral", "surprise")
SPLITS = ("train", "validation", "test")
MAX_BYTES = 8 * 1024 * 1024
REVIEW_CONFIDENCE = 0.45
REVIEW_MARGIN = 0.12

_report_cache = {"mtime": None, "data": None}
_models = {}
_cascade = None


def get_report():
    path = MODELS / "report.json"
    if not path.exists():
        return None
    mtime = path.stat().st_mtime
    if _report_cache["mtime"] != mtime:
        _report_cache["data"] = json.loads(path.read_text())
        _report_cache["mtime"] = mtime
    return _report_cache["data"]


def list_images(folder: Path):
    if not folder.exists():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def class_counts():
    counts = {}
    for split in SPLITS:
        counts[split] = {label: len(list_images(DATA / split / label)) for label in LABELS}
    return counts


def checkpoint_path(key: str) -> Path:
    return MODELS / "checkpoints" / f"{key}.keras"


def cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
        )
    return _cascade


def load_keras_model(key: str):
    if key in _models:
        return _models[key]
    path = checkpoint_path(key)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"No saved weights for {key}.")
    import fer_layers  # registers InputPrep for models that use it
    import keras

    _ = fer_layers
    _models[key] = keras.models.load_model(path, compile=False)
    return _models[key]


def model_record(report, key):
    if report is None:
        return None
    for model in report["models"]:
        if model["key"] == key:
            return model
    return None


def ensure_mean_faces():
    target = MODELS / "figures" / "mean_faces.png"
    if target.exists():
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    tiles = []
    for label in ("happy", "sad", "neutral", "surprise"):
        files = list_images(DATA / "train" / label)
        if not files:
            continue
        total = np.zeros((48, 48), dtype=np.float64)
        for path in files:
            total += np.asarray(Image.open(path).convert("L"), dtype=np.float64)
        mean = Image.fromarray((total / len(files)).astype(np.uint8), "L")
        tiles.append((label, mean.resize((180, 180), Image.Resampling.NEAREST)))
    sheet = Image.new("RGB", (196 * max(len(tiles), 1), 230), (246, 242, 234))
    draw = ImageDraw.Draw(sheet)
    for index, (label, tile) in enumerate(tiles):
        x = 8 + index * 196
        sheet.paste(tile.convert("RGB"), (x, 36))
        draw.text((x, 12), label, fill=(28, 25, 21))
    sheet.save(target)
    return target


@asynccontextmanager
async def lifespan(_app):
    if (DATA / "train").exists():
        try:
            ensure_mean_faces()
        except OSError:
            pass
    yield


app = FastAPI(title="Aperture", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    report = get_report()
    return {
        "ok": True,
        "dataset": (DATA / "train").exists(),
        "report": report is not None and not report.get("smoke", False),
        "final_model": report["final_model_key"] if report else None,
    }


@app.get("/api/overview")
def overview():
    report = get_report()
    models = []
    if report and not report.get("smoke"):
        for model in report["models"]:
            models.append({
                **{key: model[key] for key in (
                    "key", "name", "family", "color_mode", "summary",
                    "total_params", "trainable_params", "epochs_ran", "best_epoch",
                    "val_accuracy", "val_loss", "test_accuracy", "test_loss",
                    "macro_f1", "per_class", "history", "learning_rate",
                    "train_accuracy_at_best",
                )},
                "available": checkpoint_path(model["key"]).exists(),
            })
    return {
        "counts": class_counts(),
        "class_names": (report or {}).get("class_names", list(LABELS)),
        "config": None if not report or report.get("smoke") else report.get("config"),
        "final_model_key": None if not report or report.get("smoke") else report.get("final_model_key"),
        "final_model_name": None if not report or report.get("smoke") else report.get("final_model_name"),
        "final_layers": [] if not report or report.get("smoke") else report.get("final_layers", []),
        "final_summary": "" if not report or report.get("smoke") else report.get("final_summary", ""),
        "confusion_matrix_test": None if not report or report.get("smoke") else report.get("confusion_matrix_test"),
        "confusion_matrix_validation": None if not report or report.get("smoke") else report.get("confusion_matrix_validation"),
        "narrative": None if not report or report.get("smoke") else report.get("narrative"),
        "generated_at": None if not report else report.get("generated_at"),
        "models": models,
        "image_size": 48,
    }


@app.get("/api/samples")
def samples(split: str = "train", label: str = "happy", n: int = 8):
    if split not in SPLITS or label not in LABELS:
        raise HTTPException(status_code=400, detail="Unknown split or label.")
    n = max(1, min(n, 24))
    files = list_images(DATA / split / label)[:n]
    return [
        {"url": f"/media/{split}/{label}/{path.name}", "name": path.name}
        for path in files
    ]


@app.get("/media/{split}/{label}/{filename}")
def media(split: str, label: str, filename: str):
    if split not in SPLITS or label not in LABELS:
        raise HTTPException(status_code=404, detail="Unknown split or label.")
    safe = Path(filename).name
    path = DATA / split / label / safe
    if not path.exists() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(path)


@app.get("/api/mean-faces.png")
def mean_faces():
    if not (DATA / "train").exists():
        raise HTTPException(status_code=404, detail="Dataset not unpacked.")
    return FileResponse(ensure_mean_faces())


def crop_box(gray, box, margin=0.18):
    x, y, w, h = box
    dx = int(w * margin)
    dy = int(h * margin)
    height, width = gray.shape[:2]
    x1 = max(0, x - dx)
    y1 = max(0, y - dy)
    x2 = min(width, x + w + dx)
    y2 = min(height, y + h + dy)
    return x1, y1, x2, y2


def prepare_crop(image, box, channels):
    if channels == 1:
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        x1, y1, x2, y2 = crop_box(gray, box)
        face = gray[y1:y2, x1:x2]
    else:
        x1, y1, x2, y2 = crop_box(image[:, :, 0], box)
        face = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
    if face.size == 0:
        raise HTTPException(status_code=400, detail="The crop was empty.")
    interp = cv2.INTER_AREA if min(face.shape[:2]) >= 48 else cv2.INTER_LINEAR
    face = cv2.resize(face, (48, 48), interpolation=interp)
    if channels == 1:
        tensor = face.astype(np.float32).reshape(1, 48, 48, 1)
    else:
        tensor = face.astype(np.float32).reshape(1, 48, 48, 3)
    return tensor, (x1, y1, x2 - x1, y2 - y1)


def detect_faces(bgr):
    """Return boxes and how they were found.

    The training files are already 48×48 crops. A frontal-face cascade misses those,
    because it expects a face inside a larger frame. A small image is scored as the crop it is.
    """
    height, width = bgr.shape[:2]
    if max(height, width) <= 96:
        return [(0, 0, width, height)], "crop"
    scale = 1.0
    view = bgr
    if max(height, width) > 960:
        scale = 960 / max(height, width)
        view = cv2.resize(bgr, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    min_side = max(24, int(min(gray.shape[:2]) * 0.12))
    detector = cascade()
    found = detector.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(min_side, min_side))
    if len(found) == 0:
        found = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(min_side, min_side))
    boxes = []
    for x, y, w, h in found:
        boxes.append((int(x / scale), int(y / scale), int(w / scale), int(h / scale)))
    return boxes, "detected" if boxes else "full_frame"


@app.post("/api/predict")
async def predict(file: UploadFile = File(...), model_key: str = Form("")):
    report = get_report()
    if report is None or report.get("smoke"):
        raise HTTPException(status_code=409, detail="The graded model has not been written yet.")
    key = model_key or report["final_model_key"]
    record = model_record(report, key)
    if record is None:
        raise HTTPException(status_code=404, detail="Unknown model.")
    payload = await file.read()
    if not payload or len(payload) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Send an image under 8 MB.")
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="That file could not be read as an image.")

    started = time.perf_counter()
    network = load_keras_model(key)
    channels = int(network.input_shape[-1])
    class_names = report["class_names"]
    if int(network.output_shape[-1]) != len(class_names):
        raise HTTPException(status_code=500, detail="The model output does not match the class list.")

    boxes, detection = detect_faces(image)
    if detection == "full_frame":
        boxes = [(0, 0, image.shape[1], image.shape[0])]

    faces = []
    for box in boxes:
        tensor, expanded = prepare_crop(image, box, channels)
        probabilities = network(tensor, training=False).numpy()[0]
        order = np.argsort(probabilities)[::-1]
        top = int(order[0])
        second = int(order[1])
        confidence = float(probabilities[top])
        margin = float(probabilities[top] - probabilities[second])
        review = confidence < REVIEW_CONFIDENCE or margin < REVIEW_MARGIN
        top_name = class_names[top]
        second_name = class_names[second]
        if review and {top_name, second_name} == {"sad", "neutral"}:
            reason = "Sad and neutral share a closed mouth and a quiet brow. The margin is too small to act on."
        elif review:
            reason = "The top two scores are too close, or the top score is too low, to change how an assistant responds."
        else:
            reason = ""
        faces.append({
            "box": list(expanded),
            "emotion": top_name,
            "second": second_name,
            "confidence": confidence,
            "margin": margin,
            "review": review,
            "review_reason": reason,
            "probabilities": {class_names[i]: float(probabilities[i]) for i in range(len(class_names))},
        })
    faces.sort(key=lambda face: face["box"][2] * face["box"][3], reverse=True)
    elapsed = int((time.perf_counter() - started) * 1000)
    return {
        "model": key,
        "model_name": record["name"],
        "color_mode": record["color_mode"],
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "fallback": detection != "detected",
        "detection": detection,
        "elapsed_ms": elapsed,
        "faces": faces,
    }
