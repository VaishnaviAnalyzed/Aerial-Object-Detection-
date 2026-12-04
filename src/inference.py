"""Backend logic used by the Streamlit app (UI-free, reusable)."""
import json
import numpy as np
import tensorflow as tf
from PIL import Image
from common import (BEST_PATH, BEST_JSON, YOLO_WEIGHTS, ALL_MODELS, IMG_SIZE, CLASS_NAMES, model_path)


def available_models():
    return [n for n in ALL_MODELS if model_path(n).exists()]


def best_model_name():
    return json.loads(BEST_JSON.read_text())["name"] if BEST_JSON.exists() else None


def load_classifier(name=None):
    from tensorflow import keras
    path = BEST_PATH if name in (None, "best") else model_path(name)
    return keras.models.load_model(path)


def preprocess(img: Image.Image):
    """Same as training: resize to 224x224 (bilinear), normalise to [0, 1]."""
    x = np.asarray(img.convert("RGB"), dtype="float32")
    return (tf.image.resize(x, IMG_SIZE).numpy() / 255.0)[None]


def predict_image(model, img: Image.Image):
    p_drone = float(model.predict(preprocess(img), verbose=0)[0][0])
    label = CLASS_NAMES[int(p_drone > 0.5)]
    conf = p_drone if label == "drone" else 1 - p_drone
    return label, conf, {"bird": 1 - p_drone, "drone": p_drone}


def yolo_available():
    return YOLO_WEIGHTS.exists()


def load_yolo():
    from ultralytics import YOLO
    return YOLO(str(YOLO_WEIGHTS))


def detect(yolo, img: Image.Image, conf=0.25):
    r = yolo.predict(img.convert("RGB"), conf=conf, verbose=False)[0]
    boxes = [{"class": r.names[int(b.cls)], "confidence": round(float(b.conf), 3),
              "box_xyxy": [round(v) for v in b.xyxy[0].tolist()]} for b in r.boxes]
    return Image.fromarray(r.plot()[..., ::-1]), boxes
