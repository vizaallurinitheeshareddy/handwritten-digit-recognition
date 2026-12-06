# ✍️ Handwritten Digit Recognition (CNN + Streamlit)

An end-to-end deep learning project: a Convolutional Neural Network trained on MNIST, benchmarked against classic ML models, stress-tested for robustness, and deployed as a web app that reads **single digits, multi-digit numbers and uploaded photos**.

**🔗 Live demo:** _paste your Streamlit link here_

## Why this project goes beyond a basic MNIST tutorial
| Common limitation in typical MNIST projects | What this project does |
|---|---|
| Only reports one accuracy number | Compares CNN against Logistic Regression, Random Forest and SVM |
| Works on MNIST test set but fails on real drawings | MNIST-style preprocessing (crop, scale, center of mass) + data augmentation |
| Only one digit at a time | Multi-digit recognition using contour segmentation |
| No analysis of mistakes | Confusion matrix, per-class F1, misclassified image gallery |
| Unknown behaviour on distorted input | Robustness tests: rotation, shift, noise |
| Overconfident on garbage input | Confidence threshold flags uncertain predictions with `?` |

## Dataset
[MNIST](http://yann.lecun.com/exdb/mnist/): 70,000 grayscale 28x28 images of handwritten digits (60,000 train / 10,000 test), written by Census Bureau employees and high-school students. Classes are roughly balanced.

![Samples](assets/sample_digits.png)

## Related work (for context)
- LeNet-5 (LeCun et al., 1998): ≈99.05% accuracy, the classic CNN for this dataset.
- Simple CNNs in tutorials: ≈99%.
- Ensembles / heavy augmentation (e.g. Ciresan et al., 2012): ≈99.7%+.
- This project targets ≈99%+ with a lightweight single model, plus real-world usability.

## Results
_Replace with your own numbers after running the scripts._

| Model | Test accuracy |
|---|---|
| Logistic Regression | _fill_ |
| Random Forest | _fill_ |
| SVM (RBF) | _fill_ |
| **CNN (ours)** | _fill_ |

![Comparison](assets/model_comparison.png)
![Confusion matrix](assets/confusion_matrix.png)
![Robustness](assets/robustness.png)

## Model architecture
Augmentation (rotation, zoom, shift) → [Conv32 → BN → Conv32 → MaxPool → Dropout] → [Conv64 → BN → Conv64 → MaxPool → Dropout] → Flatten → Dense128 → Dropout → Softmax(10). Adam optimizer, sparse categorical cross-entropy, early stopping.

## Limitations
- Only recognises digits 0-9; other symbols are forced into a digit (mitigated by a confidence threshold).
- Multi-digit mode needs digits that do not touch each other.
- Photos with heavy shadows or very thin pen strokes can fail (global Otsu thresholding).
- MNIST is mostly Western-style digits; other writing styles may be less accurate.

## Future work
Reject class for non-digits, EMNIST for letters, CRNN/CTC for connected handwriting, TensorFlow Lite export, adaptive thresholding for photos.

## Run locally
```bash
git clone https://github.com/<your-username>/handwritten-digit-recognition.git
cd handwritten-digit-recognition
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train.py                  # trains CNN, saves model + plots
python baselines.py              # compares with classic ML
python robustness.py             # stress tests
streamlit run app.py
```

## Project structure
```
├── app.py            # Streamlit web app
├── train.py          # CNN training + evaluation + plots
├── baselines.py      # Logistic Regression / Random Forest / SVM comparison
├── robustness.py     # rotation / shift / noise tests
├── INTERVIEW_QA.md   # preparation notes
├── models/           # saved CNN
└── assets/           # plots and metrics
```
