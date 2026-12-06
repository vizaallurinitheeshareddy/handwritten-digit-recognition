"""Streamlit app: draw digits or upload a photo, get predictions."""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="wide")
LOW_CONFIDENCE = 0.60


@st.cache_resource
def get_model():
    return load_model("models/mnist_cnn.keras")


# ---------------- image processing ----------------
def to_mnist(binary_crop: np.ndarray) -> np.ndarray:
    """Turn a cropped white-on-black digit into a centered 28x28 MNIST-style image."""
    h, w = binary_crop.shape
    scale = 20.0 / max(h, w)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(binary_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    y0, x0 = (28 - new_h) // 2, (28 - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    # MNIST digits are centered by center of mass, so do the same
    m = cv2.moments(canvas)
    if m["m00"] > 0:
        cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
        shift = np.float32([[1, 0, 14 - cx], [0, 1, 14 - cy]])
        canvas = cv2.warpAffine(canvas, shift, (28, 28))
    return canvas.astype("float32") / 255.0


def find_digits(gray: np.ndarray, single: bool = False):
    """gray: uint8, white digits on black. Returns list of (box, 28x28 image)."""
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if binary.sum() == 0:
        return []
    if single:
        ys, xs = np.where(binary > 0)
        boxes = [(xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)]
    else:
        k = max(3, int(min(gray.shape) * 0.03))
        dilated = cv2.dilate(binary, np.ones((k, k), np.uint8))  # joins broken strokes
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = 0.0015 * gray.size
        boxes = [cv2.boundingRect(c) for c in contours]
        boxes = sorted([b for b in boxes if b[2] * b[3] > min_area], key=lambda b: b[0])
    out = []
    for (x, y, w, h) in boxes:
        out.append(((x, y, w, h), to_mnist(binary[y:y + h, x:x + w])))
    return out


def predict_digits(gray: np.ndarray, single: bool):
    found = find_digits(gray, single)
    if not found:
        return None
    batch = np.stack([img for _, img in found])[..., None]
    probs = get_model().predict(batch, verbose=0)
    return found, probs


def annotate(gray, found, probs):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for ((x, y, w, h), _), p in zip(found, probs):
        d, conf = int(np.argmax(p)), float(p.max())
        color = (0, 200, 0) if conf >= LOW_CONFIDENCE else (255, 165, 0)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
        cv2.putText(vis, str(d), (x, max(15, y - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return vis


def show_results(gray, single):
    result = predict_digits(gray, single)
    if result is None:
        st.info("No digit found yet.")
        return
    found, probs = result
    preds = [int(np.argmax(p)) for p in probs]
    confs = [float(p.max()) for p in probs]
    text = "".join(str(d) if c >= LOW_CONFIDENCE else "?" for d, c in zip(preds, confs))
    st.metric("Prediction", text)
    if min(confs) < LOW_CONFIDENCE:
        st.warning("Low confidence on some digits (shown as '?'). Try writing more clearly.")
    st.image(annotate(gray, found, probs), caption="Detected digits (green = confident, orange = unsure)")
    if len(found) == 1:
        st.bar_chart(pd.DataFrame({"probability": probs[0]}, index=[str(i) for i in range(10)]))
    else:
        st.dataframe(pd.DataFrame({"Position": range(1, len(preds) + 1), "Digit": preds,
                                   "Confidence": [f"{c:.1%}" for c in confs]}), hide_index=True)
    with st.expander("What the model sees (28x28 inputs)"):
        cols = st.columns(min(len(found), 8))
        for col, (_, img) in zip(cols, found):
            col.image(img, width=70, clamp=True)


# ---------------- UI ----------------
st.title("✍️ Handwritten Digit Recognition")
st.caption("CNN trained on MNIST · supports single digits, multi-digit numbers and photo upload")
tab_draw, tab_upload, tab_perf, tab_about = st.tabs(["✏️ Draw", "📷 Upload photo", "📊 Model performance", "ℹ️ About & limitations"])

with tab_draw:
    mode = st.radio("Mode", ["Single digit", "Multiple digits (write left to right with gaps)"], horizontal=True)
    single = mode == "Single digit"
    left, right = st.columns([1, 1])
    with left:
        canvas = st_canvas(
            fill_color="black", stroke_width=16, stroke_color="white", background_color="black",
            height=280, width=280 if single else 560, drawing_mode="freedraw",
            key=f"canvas_{single}",
        )
        st.caption("Use the trash icon under the canvas to clear.")
    with right:
        if canvas.image_data is not None:
            gray = canvas.image_data[:, :, :3].mean(axis=2).astype(np.uint8)
            show_results(gray, single)

with tab_upload:
    st.write("Upload a photo of digits written **dark on white paper** with even lighting.")
    up = st.file_uploader("Image", type=["png", "jpg", "jpeg"])
    if up:
        img = ImageOps.exif_transpose(Image.open(up)).convert("L")
        img.thumbnail((900, 900))
        arr = np.array(img)
        if np.median(arr) > 127:        # light background -> invert to white-on-black
            arr = 255 - arr
        show_results(arr, single=False)

with tab_perf:
    st.write("All numbers below were produced by `train.py`, `baselines.py` and `robustness.py`.")
    cmp_path = Path("assets/model_comparison.json")
    if cmp_path.exists():
        st.subheader("CNN vs classic ML models")
        st.dataframe(pd.DataFrame(json.loads(cmp_path.read_text())), hide_index=True)
    for path, cap in [("assets/model_comparison.png", "Model comparison"),
                      ("assets/training_curves.png", "Training curves"),
                      ("assets/confusion_matrix.png", "Confusion matrix"),
                      ("assets/misclassified.png", "Misclassified examples"),
                      ("assets/robustness.png", "Robustness to rotation, shift and noise")]:
        if Path(path).exists():
            st.image(path, caption=cap)

with tab_about:
    st.markdown("""
**Dataset:** MNIST - 70,000 grayscale 28x28 images (60,000 train / 10,000 test) of digits 0-9.

**Model:** 4-layer CNN with batch normalization, dropout and data augmentation.

**Known limitations**
- Trained only on digits: any other symbol (letters, scribbles) is forced into a digit 0-9. Low-confidence results are flagged with `?`.
- MNIST is clean and centered. Real photos need preprocessing, and very messy handwriting or shadows can still fail.
- Multi-digit mode uses contour detection, so digits must not touch or overlap. Disconnected strokes may be split or merged incorrectly.
- Commonly confused pairs: 4/9, 3/5, 7/1, 2/7.
""")
