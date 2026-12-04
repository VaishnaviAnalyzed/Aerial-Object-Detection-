"""Streamlit frontend:  streamlit run app.py"""
import sys
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent / "src"))
from common import REPORTS_DIR, MODEL_LABELS, ALL_MODELS
import inference as inf

st.set_page_config(page_title="Aerial Object Classification & Detection", page_icon="🛰️", layout="wide")
st.title("🛰️ Aerial Object Classification & Detection")
st.caption("Bird vs Drone: Custom CNN + Transfer Learning classifiers and YOLOv8 detection")


@st.cache_resource
def get_classifier(name):
    return inf.load_classifier(name)


@st.cache_resource
def get_yolo():
    return inf.load_yolo()


avail, best = inf.available_models(), inf.best_model_name()
with st.sidebar:
    st.header("Models")
    for n in ALL_MODELS:
        st.write(("✅ " if n in avail else "❌ not trained: ") + MODEL_LABELS[n])
    st.write(("✅ " if inf.yolo_available() else "❌ not trained: ") + "YOLOv8")
    options = {f"Best model ({MODEL_LABELS.get(best, '-')})": "best"} if best else {}
    options.update({MODEL_LABELS[n]: n for n in avail})
    choice = st.selectbox("Classification model", list(options)) if options else None
    conf_thr = st.slider("YOLOv8 confidence threshold", 0.05, 0.95, 0.25, 0.05)

up = st.file_uploader("Upload an aerial image", type=["jpg", "jpeg", "png"])
img = Image.open(up) if up else None
t_cls, t_all, t_det, t_rep = st.tabs(["🔍 Classification", "🧪 Compare all models", "📦 YOLOv8 detection", "📊 Model comparison report"])

with t_cls:
    if not avail:
        st.warning("No trained classifier found. Run `python src/train_classification.py` first.")
    elif img is None:
        st.info("Upload an image above.")
    else:
        name = options[choice]
        label, conf, probs = inf.predict_image(get_classifier(name), img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Uploaded image", width="stretch")
        c2.subheader(f"Prediction: {'🐦' if label == 'bird' else '🚁'} {label.upper()}")
        c2.metric("Confidence", f"{conf:.1%}")
        c2.bar_chart(pd.Series(probs, name="probability"))

with t_all:
    if not avail:
        st.warning("No trained classifier found.")
    elif img is None:
        st.info("Upload an image above to run it through every trained model.")
    else:
        rows = []
        for n in avail:
            label, conf, probs = inf.predict_image(get_classifier(n), img)
            rows.append({"Model": MODEL_LABELS[n], "Prediction": label.upper(),
                         "Confidence": f"{conf:.1%}", "P(drone)": round(probs["drone"], 4)})
        df = pd.DataFrame(rows)
        c1, c2 = st.columns([1, 2])
        c1.image(img, width="stretch")
        c2.dataframe(df, width="stretch", hide_index=True)
        votes = df.Prediction.value_counts()
        c2.success(f"Consensus: **{votes.idxmax()}** ({votes.max()} of {len(df)} models agree)")
        if len(avail) < len(ALL_MODELS):
            c2.caption("Missing models: " + ", ".join(MODEL_LABELS[n] for n in ALL_MODELS if n not in avail))
        if inf.yolo_available():
            out, boxes = inf.detect(get_yolo(), img, conf_thr)
            st.subheader("YOLOv8 detection")
            st.image(out, width="stretch", caption=f"{len(boxes)} object(s) detected")

with t_det:
    if not inf.yolo_available():
        st.info("YOLOv8 weights not found. Run `python src/train_yolo.py` to enable detection.")
    elif img is None:
        st.info("Upload an image above.")
    else:
        out, boxes = inf.detect(get_yolo(), img, conf_thr)
        st.image(out, caption=f"{len(boxes)} object(s) detected", width="stretch")
        if boxes:
            st.dataframe(pd.DataFrame(boxes), width="stretch")
        else:
            st.warning("Nothing detected at this threshold - try lowering it in the sidebar.")

with t_rep:
    csv = REPORTS_DIR / "model_comparison.csv"
    if csv.exists():
        st.dataframe(pd.read_csv(csv), width="stretch")
        for n in ALL_MODELS:
            cm, cv = REPORTS_DIR / f"{n}_confusion_matrix.png", REPORTS_DIR / f"{n}_curves.png"
            if cm.exists():
                st.subheader(MODEL_LABELS[n])
                a, b = st.columns(2)
                a.image(str(cm), width="stretch")
                b.image(str(cv), width="stretch")
    else:
        st.info("Train the models to see the comparison report.")
    for f in ("yolo_results.png", "yolo_confusion_matrix.png"):
        if (REPORTS_DIR / f).exists():
            st.subheader("YOLOv8: " + f[5:-4].replace("_", " "))
            st.image(str(REPORTS_DIR / f), width="stretch")
