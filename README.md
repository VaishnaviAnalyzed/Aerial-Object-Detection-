# Aerial Object Classification & Detection (Bird vs Drone)

Domain: aerial surveillance, wildlife monitoring, security & defense.
Classify aerial images as **Bird** or **Drone** (Custom CNN + Transfer Learning) and optionally **detect** them with YOLOv8.
Deployed with Streamlit.

## Project structure (maps to the project brief)
| Brief section | Where |
|---|---|
| 1. Understand the dataset | `src/eda_preprocess.py`, `notebooks/01_...` |
| 2. Preprocessing (224x224, normalise to [0,1]) | `src/common.py: to_unit()`, `train_classification.py: load_split()` |
| 3. Augmentation (rotation, flip, zoom, brightness, crop) | `src/common.py: augmentation()` |
| 4. Models: Custom CNN, ResNet50, MobileNetV2, EfficientNetB0 (fine-tuned) | `src/common.py` |
| 5. Training (EarlyStopping, ModelCheckpoint; accuracy/precision/recall/F1) | `src/train_classification.py` |
| 6. Evaluation (confusion matrix, classification report, accuracy/loss plots) | `reports/` (generated) |
| 7. Comparison (accuracy, time, generalisation) + best model saved | `reports/model_comparison.csv/.md`, `models/best_classifier.keras` |
| Optional YOLOv8 (data.yaml, train, validate, infer) | `src/train_yolo.py`, `notebooks/03_...` |
| Streamlit (upload, Bird/Drone + confidence, YOLO boxes) | `app.py` (+ `src/inference.py` backend) |
| Notebooks | `notebooks/` |

## Setup
```
pip install -r requirements.txt
```
Unzip the datasets so you get:
```
data/classification_dataset/{train,valid,test}/{bird,drone}/*.jpg
data/object_detection_Dataset/{train,valid,test}/{images,labels}/    (YOLOv8 format; its own data.yaml is optional)
```
(Other locations: set env vars `CLS_DATA` / `DET_DATA`.)

## Run
```
python src/eda_preprocess.py          # 1. dataset inspection
python src/train_classification.py    # 2. trains all 4 classifiers, evaluates, compares, saves the best
python src/train_yolo.py --epochs 50  # 3. YOLOv8 (add --device 0 for a GPU)
streamlit run app.py                  # 4. UI
```
Quick test of the pipeline: `python src/train_classification.py --models custom_cnn --epochs 2`.
Models can be trained in stages; `reports/model_comparison.csv` accumulates and the best model is re-selected each time.
GPU recommended (e.g. Google Colab): the notebooks in `notebooks/` run unchanged there.

## Streamlit app
- **Classification**: pick the best model or any single model; shows Bird/Drone + confidence.
- **Compare all models**: one image through all 4 classifiers (+ consensus) and YOLOv8 side by side.
- **YOLOv8 detection**: bounding boxes, class, confidence; adjustable threshold.
- **Model comparison report**: table, confusion matrices, curves, YOLO results.

## Notes
- Model files are named `models/cls_<name>.keras`; YOLO weights `models/yolov8_best.pt`.
- Class imbalance (bird 1414 vs drone 1248) is handled with class weights.
- Transfer models: head training, then fine-tuning the last 30 layers at LR 1e-5 (BatchNorm frozen).
- Best model = highest test F1, then accuracy.
- YOLO class order comes from the dataset's yaml if present, else `--names bird drone`; check it matches your labels.
