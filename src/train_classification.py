"""Steps 3-7: train Custom CNN + Transfer Learning models, evaluate, compare, save the best.

Usage:  python src/train_classification.py --models custom_cnn mobilenetv2 resnet50 efficientnetb0
"""
import argparse, json, shutil, time
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
from common import *


def load_split(split, batch, shuffle):
    ds = tf.keras.utils.image_dataset_from_directory(      # resize to 224x224
        CLS_DATA / split, label_mode="binary", class_names=CLASS_NAMES,
        image_size=IMG_SIZE, batch_size=batch, shuffle=shuffle, seed=42)
    return to_unit(ds).prefetch(tf.data.AUTOTUNE)           # normalise to [0, 1]


def class_weights():
    n = [len(list((CLS_DATA / "train" / c).glob("*.jpg"))) for c in CLASS_NAMES]
    tot = sum(n)
    return {i: tot / (2 * k) for i, k in enumerate(n)}


def compile_model(m, lr):
    m.compile(optimizer=keras.optimizers.Adam(lr), loss="binary_crossentropy",
              metrics=["accuracy", keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall")])


def callbacks(path, threshold=None):
    return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(str(path), monitor="val_loss", save_best_only=True,
                                            initial_value_threshold=threshold)]


def merge(h1, h2=None):
    h = {k: list(v) for k, v in h1.history.items()}
    if h2:
        for k, v in h2.history.items():
            h[k] += v
    return h


def train_one(name, train_ds, val_ds, epochs, ft_epochs, cw):
    model, base = build_custom_cnn() if name == "custom_cnn" else build_transfer(name)
    path = model_path(name)
    t0 = time.time()
    compile_model(model, 1e-3)
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=cw, callbacks=callbacks(path))
    h2 = None
    if base is not None and ft_epochs > 0:        # fine-tune top of the pretrained backbone
        base.trainable = True
        for l in base.layers[:-30]:
            l.trainable = False
        for l in base.layers:
            if isinstance(l, keras.layers.BatchNormalization):
                l.trainable = False
        compile_model(model, 1e-5)
        best = min(h1.history["val_loss"])
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=ft_epochs, class_weight=cw,
                       callbacks=callbacks(path, threshold=best))
    return path, merge(h1, h2), time.time() - t0


def evaluate(name, path, test_ds, hist, secs):
    model = keras.models.load_model(path)
    y_true = np.concatenate([y.numpy() for _, y in test_ds]).ravel().astype(int)
    y_pred = (model.predict(test_ds, verbose=0).ravel() > 0.5).astype(int)
    print(f"\n=== {name} ===\n", classification_report(y_true, y_pred, target_names=CLASS_NAMES))

    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"{name} - confusion matrix")
    plt.savefig(REPORTS_DIR / f"{name}_confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, k in zip(ax, ["accuracy", "loss"]):
        a.plot(hist[k], label="train"); a.plot(hist[f"val_{k}"], label="val"); a.set_title(f"{name} {k}"); a.legend()
    plt.savefig(REPORTS_DIR / f"{name}_curves.png", dpi=150, bbox_inches="tight"); plt.close()

    return {"model": name, "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0), "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1": f1_score(y_true, y_pred, zero_division=0), "train_time_min": round(secs / 60, 1),
            "val_acc_final": hist["val_accuracy"][-1], "train_acc_final": hist["accuracy"][-1]}


def write_report(df):
    """Model comparison report (markdown) - accuracy, training time, generalisation."""
    cols = list(df.columns)
    md = ["# Model Comparison Report", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]) for c in cols) + " |" for _, r in df.iterrows()]
    best, fast = df.iloc[0], df.sort_values("train_time_min").iloc[0]
    gen = df.assign(a=df.generalisation_gap.abs()).sort_values("a").iloc[0]
    md += ["", f"- **Best model (highest test F1, then accuracy):** {best.model} - accuracy {best.accuracy:.4f}, F1 {best.f1:.4f}",
           f"- **Fastest to train:** {fast.model} ({fast.train_time_min} min)",
           f"- **Smallest train/validation accuracy gap (generalisation):** {gen.model} ({gen.generalisation_gap})",
           "- Train accuracy is measured with augmentation active, so a small negative gap is normal.",
           f"- Selected for Streamlit deployment: `models/best_classifier.keras` ({best.model})"]
    (REPORTS_DIR / "model_comparison.md").write_text("\n".join(md))


def finalize(results):
    """Merge with earlier runs, compare, write report, save the best model for Streamlit."""
    df = pd.DataFrame(results).round(4)
    df["generalisation_gap"] = (df.train_acc_final - df.val_acc_final).round(4)
    prev = REPORTS_DIR / "model_comparison.csv"      # keep earlier runs so models can be trained in stages
    if prev.exists():
        old = pd.read_csv(prev)
        old = old[~old.model.isin(df.model) & old.model.map(lambda m: model_path(m).exists())]
        df = pd.concat([df, old], ignore_index=True)
    df = df.sort_values(["f1", "accuracy"], ascending=False).reset_index(drop=True)
    df.to_csv(prev, index=False)
    write_report(df)
    print("\n", df.to_string(index=False))
    best = df.iloc[0].model
    shutil.copy(model_path(best), BEST_PATH)
    BEST_JSON.write_text(json.dumps({"name": best, "class_names": CLASS_NAMES}))
    print(f"\nBest model: {best} -> models/best_classifier.keras (used by the Streamlit app)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--ft-epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()

    train_ds, val_ds = load_split("train", a.batch, True), load_split("valid", a.batch, False)
    test_ds, cw = load_split("test", a.batch, False), class_weights()
    results = []
    for name in a.models:
        path, hist, secs = train_one(name, train_ds, val_ds, a.epochs, a.ft_epochs, cw)
        results.append(evaluate(name, path, test_ds, hist, secs))

    finalize(results)


if __name__ == "__main__":
    main()
