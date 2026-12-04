"""Optional: YOLOv8 object detection.
Steps: 1 install YOLOv8 -> 2 dataset (already in YOLO format) -> 3 data.yaml -> 4 train -> 5 validate -> 6 inference.

Usage:  python src/train_yolo.py --epochs 50
"""
import argparse, shutil, sys
import yaml
from ultralytics import YOLO          # step 1: pip install ultralytics
from common import DET_DATA, MODELS_DIR, REPORTS_DIR, ROOT, YOLO_WEIGHTS


def find_images(split_names):
    for s in split_names:
        for cand in (DET_DATA / s / "images", DET_DATA / "images" / s):
            if cand.exists():
                return cand
    return None


def make_yaml(names):
    """Step 3: create data.yaml with absolute paths (class names reused from the dataset's yaml if present)."""
    own = next(iter(DET_DATA.glob("*.yaml")), None)
    if own:
        n = yaml.safe_load(own.read_text()).get("names", names)
        names = list(n.values()) if isinstance(n, dict) else list(n)
    train, val, test = find_images(["train"]), find_images(["valid", "val"]), find_images(["test"])
    if train is None or val is None:
        sys.exit(f"Could not find train/valid image folders under {DET_DATA}\n"
                 "Expected  <DET_DATA>/train/images  and  <DET_DATA>/valid/images  (set env var DET_DATA if elsewhere).")
    cfg = {"path": str(DET_DATA.resolve()), "train": str(train.resolve()), "val": str(val.resolve()),
           "nc": len(names), "names": names}
    if test:
        cfg["test"] = str(test.resolve())
    out = ROOT / "data.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"data.yaml written: classes={names}  (the order must match your label files: 0={names[0]})")
    return out, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default=None, help="e.g. 0 for GPU, cpu")
    ap.add_argument("--names", nargs="+", default=["bird", "drone"])
    a = ap.parse_args()

    data, test = make_yaml(a.names)
    model = YOLO(a.weights)
    model.train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                project=str(ROOT / "runs"), name="yolov8_aerial", exist_ok=True, patience=15)   # step 4
    run = ROOT / "runs" / "yolov8_aerial"
    best = YOLO(str(run / "weights" / "best.pt"))
    m = best.val(data=str(data), device=a.device)                                                  # step 5
    print(f"Validation: precision={m.box.mp:.3f} recall={m.box.mr:.3f} mAP50={m.box.map50:.3f} mAP50-95={m.box.map:.3f}")
    if test:                                                                                        # step 6
        best.predict(str(test), save=True, conf=0.25, device=a.device,
                     project=str(ROOT / "runs"), name="predictions", exist_ok=True)
        print("Test predictions saved in runs/predictions")
    shutil.copy(run / "weights" / "best.pt", YOLO_WEIGHTS)
    for src, dst in (("results.png", "yolo_results.png"), ("confusion_matrix.png", "yolo_confusion_matrix.png")):
        if (run / src).exists():
            shutil.copy(run / src, REPORTS_DIR / dst)
    print("Saved models/yolov8_best.pt (used by the Streamlit app)")


if __name__ == "__main__":
    main()
