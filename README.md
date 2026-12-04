<div align="center">

# 🛰️ Aerial Object Classification & Detection

**Is it a bird or a drone?** Deep-learning classification with Custom CNN + Transfer Learning, an optional YOLOv8 detector, and an interactive Streamlit app.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

---

## 📑 Table of contents
1. [Overview](#-overview)
2. [Use cases](#-use-cases)
3. [How it works](#-how-it-works)
4. [Dataset](#-dataset)
5. [Project structure](#-project-structure)
6. [Installation](#-installation)
7. [Usage](#-usage)
8. [Streamlit app](#-streamlit-app)
9. [Results](#-results)
10. [YOLOv8 status](#-yolov8-status)
11. [Troubleshooting](#-troubleshooting)
12. [Limitations & future work](#-limitations--future-work)
13. [License](#-license)

## 🔎 Overview
Distinguishing drones from birds matters for airspace safety, wildlife protection and security. This project:
- classifies aerial images into **Bird** or **Drone**,
- compares a **Custom CNN** against fine-tuned **MobileNetV2, ResNet50 and EfficientNetB0**,
- automatically saves the best model for deployment,
- provides a **YOLOv8** pipeline to locate and label objects with bounding boxes (optional),
- serves everything through a **Streamlit** web app.

## 🎯 Use cases
| Area | Application |
|---|---|
| Wildlife protection | Detect birds near wind farms or airports to prevent accidents |
| Security & defense | Identify drones in restricted airspace for timely alerts |
| Airport safety | Monitor runway zones for bird activity (bird-strike prevention) |
| Environmental research | Track bird populations from aerial footage without misclassification |

## ⚙️ How it works
```
Images ─► Resize 224×224 ─► Normalise [0,1] ─► Augmentation ─► Model ─► Bird / Drone + confidence
                                              (train only)
```
| Step | Details |
|---|---|
| Understand data | Folder structure, images per class, imbalance check, sample plots |
| Preprocessing | Resize to 224×224, normalise pixels to [0, 1] |
| Augmentation | Rotation, flipping, zoom, brightness, cropping (translation) |
| Custom CNN | 4 conv blocks (Conv → BatchNorm → MaxPool → Dropout), global pooling, dense + dropout, sigmoid output |
| Transfer learning | MobileNetV2, ResNet50, EfficientNetB0 with ImageNet weights; train head, then fine-tune the last 30 layers |
| Training | EarlyStopping, ModelCheckpoint, class weights; tracks accuracy, precision, recall, F1 |
| Evaluation | Confusion matrix, classification report, accuracy/loss curves |
| Comparison | Accuracy, training time, generalisation gap; best model (by F1) saved for the app |

## 📦 Dataset
| Split | Bird | Drone |
|---|---|---|
| Train | 1414 | 1248 |
| Validation | 217 | 225 |
| Test | 121 | 94 |

RGB `.jpg` images (3319 total). The data is **not included** in this repo. Expected layout:
```
data/classification_dataset/{train,valid,test}/{bird,drone}/*.jpg
data/object_detection_Dataset/{train,valid,test}/{images,labels}/     # optional, YOLOv8 format
```
Use the `CLS_DATA` / `DET_DATA` environment variables if your data is elsewhere.

## 🗂️ Project structure
```
├── app.py                         Streamlit frontend
├── requirements.txt
├── src/
│   ├── common.py                  config, preprocessing, augmentation, model builders
│   ├── eda_preprocess.py          dataset inspection & plots
│   ├── train_classification.py    training, evaluation, comparison, best-model selection
│   ├── train_yolo.py              YOLOv8: data.yaml → train → validate → inference
│   └── inference.py               backend functions used by the app
├── notebooks/
│   ├── 01_eda_preprocessing_augmentation.ipynb
│   ├── 02_classification_training_evaluation.ipynb
│   └── 03_yolov8_detection.ipynb
├── models/                        trained models (not tracked in git)
├── reports/                       confusion matrices, curves, comparison report
└── data/                          datasets (not tracked in git)
```

## 🚀 Installation
```bash
git clone https://github.com/<your-username>/aerial-object-classification-detection.git
cd aerial-object-classification-detection
python -m venv .venv && .venv\Scripts\activate      # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

## ▶️ Usage
```bash
python src/eda_preprocess.py            # 1. inspect the dataset
python src/train_classification.py      # 2. train + evaluate + compare the 4 classifiers
python src/train_yolo.py --epochs 50    # 3. (optional) train YOLOv8
streamlit run app.py                    # 4. launch the app
```
- Quick test: `python src/train_classification.py --models custom_cnn --epochs 2`
- Train in stages: `--models mobilenetv2 resnet50 ...`; the comparison table accumulates across runs.
- A GPU is strongly recommended (Google Colab works; the notebooks run there unchanged).

## 🖥️ Streamlit app
Open the app, upload an aerial image, and use the tabs:

| Tab | Description |
|---|---|
| 🔍 Classification | Bird/Drone prediction with confidence from the best (or a selected) model |
| 🧪 Compare all models | The same image through every trained classifier, with a consensus result |
| 📦 YOLOv8 detection | Bounding boxes, class and confidence; adjustable threshold |
| 📊 Model comparison report | Metrics table, confusion matrices, accuracy/loss curves |

The sidebar shows which models are trained.

## 📊 Results
> Paste the table generated in `reports/model_comparison.md` after training.

| Model | Accuracy | Precision | Recall | F1 | Train time (min) |
|---|---|---|---|---|---|
| Custom CNN | 0.8 | 0.8923 | 0.617 | 0.7296 | 3.1 |
| MobileNetV2 | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 3.8 |
| ResNet50 | 0.9814 | 0.9787 | 0.9787 | 0.9787 | 7.2 |
| EfficientNetB0 | 0.986 | 0.9892 | 0.9787 | 0.984 | 5 |

**Best model:** _to be filled_  ·  Confusion matrices and curves: see [`reports/`](reports/).

## 📡 YOLOv8 status
The YOLOv8 pipeline is implemented and was tested end to end (data.yaml → train → validate → predict) on a small
stand-in dataset. It has **not** been trained on the official object-detection dataset, so the detection tab stays
inactive until `models/yolov8_best.pt` exists.

## 🛠️ Troubleshooting
| Problem | Fix |
|---|---|
| "No trained classifier found" in the app | Run `train_classification.py`, or copy trained models into `models/` |
| `Found 0 files` while training | Check the dataset path/layout, or set `CLS_DATA` |
| pip download times out | `pip install --default-timeout=1000 --retries 10 <package>` |
| Predictions look wrong after updating the code | Delete old files in `models/` and retrain (older models use a different input format) |

## 🔭 Limitations & future work
- Binary task only (Bird vs Drone); no species or drone-type recognition
- Works best on images similar to the training data
- Next: train YOLOv8 on the full detection dataset, video/real-time inference, ONNX/TFLite export

## 📄 License
Released under the MIT License, see [LICENSE](LICENSE).

<div align="center">Made by <b>Your Name</b> · <a href="https://github.com/your-username">GitHub</a></div>
