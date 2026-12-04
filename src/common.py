"""Shared config, preprocessing, augmentation and model builders (Custom CNN + Transfer Learning)."""
import os
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)                    # PDF: resize to 224x224 for classification
CLASS_NAMES = ["bird", "drone"]          # bird -> 0, drone -> 1 (sigmoid output = P(drone))
ALL_MODELS = ["custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0"]
MODEL_LABELS = {"custom_cnn": "Custom CNN", "mobilenetv2": "MobileNetV2",
                "resnet50": "ResNet50", "efficientnetb0": "EfficientNetB0"}

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR, REPORTS_DIR = ROOT / "models", ROOT / "reports"
CLS_DATA = Path(os.getenv("CLS_DATA", ROOT / "data" / "classification_dataset"))
DET_DATA = Path(os.getenv("DET_DATA", ROOT / "data" / "object_detection_Dataset"))
BEST_PATH = MODELS_DIR / "best_classifier.keras"
BEST_JSON = MODELS_DIR / "best_classifier.json"
YOLO_WEIGHTS = MODELS_DIR / "yolov8_best.pt"
for d in (MODELS_DIR, REPORTS_DIR):
    d.mkdir(exist_ok=True)


def model_path(name):
    return MODELS_DIR / f"cls_{name}.keras"


def to_unit(ds):
    """Data preprocessing: normalise pixel values to [0, 1] (images are already resized to 224x224)."""
    return ds.map(lambda x, y: (x / 255.0, y), num_parallel_calls=tf.data.AUTOTUNE)


@keras.utils.register_keras_serializable(package="aerial")
class ResNetPreprocess(layers.Layer):
    """[0,1] input -> ResNet50's own preprocessing (0-255, RGB->BGR, mean subtraction)."""
    def call(self, x):
        return x[..., ::-1] * 255.0 - tf.constant([103.939, 116.779, 123.68])


def augmentation():
    """Data augmentation: rotation, flipping, zoom, brightness, cropping (translation). Training only."""
    return keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.15),
        layers.RandomTranslation(0.1, 0.1),
        layers.RandomBrightness(0.2, value_range=(0, 1)),
    ], name="augmentation")


def build_custom_cnn():
    """Custom CNN: conv layers, pooling, dropout, batch normalisation, dense output layer."""
    inp = keras.Input((*IMG_SIZE, 3))                 # input already in [0, 1]
    x = augmentation()(inp)
    for f in (32, 64, 128, 256):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name="custom_cnn"), None


def build_transfer(name):
    """Transfer learning: ResNet50 / MobileNet(V2) / EfficientNetB0 with ImageNet weights, fine-tuned later."""
    apps = keras.applications
    cfg = {  # each backbone gets the preprocessing it was pretrained with, converted from [0,1] input
        "mobilenetv2": (apps.MobileNetV2, layers.Rescaling(2.0, offset=-1.0)),
        "resnet50": (apps.ResNet50, ResNetPreprocess()),
        "efficientnetb0": (apps.EfficientNetB0, layers.Rescaling(255.0)),
    }
    ctor, prep = cfg[name]
    base = ctor(include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3))
    base.trainable = False
    inp = keras.Input((*IMG_SIZE, 3))
    x = prep(augmentation()(inp))
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out, name=name), base
