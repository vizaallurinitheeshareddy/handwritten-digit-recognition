# ✍️ Handwritten Digit Recognition (CNN + Streamlit)

An end-to-end deep learning project: a Convolutional Neural Network trained on MNIST, benchmarked against classic ML models, stress-tested for robustness, and deployed as a web app that reads **single digits, multi-digit numbers and uploaded photos**.

**🔗 Live demo:** https://handwritten-digit-recognition-k6ybfrglyb4xgvso8yzcot.streamlit.app/

## Why this project goes beyond a basic MNIST tutorial
| Common limitation in typical MNIST projects | What this project does |
|---|---|
| Only reports one accuracy number | Compares the CNN against Logistic Regression, Random Forest and SVM |
| Works on MNIST test set but fails on real drawings | MNIST-style preprocessing (crop, scale, center of mass, smoothing) + data augmentation |
| Only one digit at a time | Multi-digit recognition using contour segmentation |
| No analysis of mistakes | Confusion matrix, per-class F1, misclassified image gallery |
| Unknown behaviour on distorted input | Robustness tests: rotation, shift, noise |
| Overconfident on unclear input | Confidence threshold flags uncertain predictions with `?` |

## Dataset
[MNIST](http://yann.lecun.com/exdb/mnist/): 70,000 grayscale 28x28 images of handwritten digits (60,000 train / 10,000 test), written by Census Bureau employees and high-school students. Classes are roughly balanced.

![Samples](assets/sample_digits.png)

## Related work (for context)
- LeNet-5 (LeCun et al., 1998): about 99.05% accuracy, the classic CNN for this dataset.
- Simple CNNs in tutorials: about 99%.
- Ensembles with heavy augmentation (e.g. Ciresan et al., 2012): about 99.7%+.
- This project reaches about 99.2% with a lightweight single model, plus real-world usability (drawing, multi-digit, photo upload).

## Results

| Model | Test accuracy |
|---|---|
| Logistic Regression | 92.67% |
| Random Forest | 97.04% |
| SVM (RBF, trained on 20k images) | 97.69% |
| **CNN (ours)** | **99.2%** |

The CNN beats the best classic model by about 1.5 points and Logistic Regression by about 6.5 points, because convolutions learn local patterns (edges, curves) that flat pixel vectors cannot capture.

![Model comparison](assets/model_comparison.png)
![Training curves](assets/training_curves.png)
![Confusion matrix](assets/confusion_matrix.png)
![Misclassified examples](assets/misclassified.png)

## Robustness analysis
Evaluated on the first 3,000 test images (baseline on this subset: 98.7%).

| Perturbation | Accuracy |
|---|---|
| Rotate -20° / -10° / +10° / +20° | 98.67% / 98.87% / 98.67% / 98.37% |
| Shift 3px right / down | 98.5% / 97.9% |
| Gaussian noise σ=0.2 | 53.2% |
| Gaussian noise σ=0.4 | 20.5% |

The model is robust to rotation and small shifts (thanks to augmentation) but very sensitive to heavy pixel noise, since no noise augmentation was used in training.

![Robustness](assets/robustness.png)

## Model architecture
Augmentation (rotation, zoom, shift) → [Conv32 → BatchNorm → Conv32 → MaxPool → Dropout] → [Conv64 → BatchNorm → Conv64 → MaxPool → Dropout] → Flatten → Dense128 → Dropout → Softmax(10).
Adam optimizer, sparse categorical cross-entropy, early stopping on validation loss.

## Limitations
- Only recognises digits 0-9; other symbols are forced into a digit (mitigated by a confidence threshold that shows `?`).
- Sensitive to heavy pixel noise (accuracy drops to 53% at σ=0.2) because training used no noise augmentation.
- Mouse-drawn digits differ from clean MNIST scans, so some styles (for example a "1" with a base line) get lower confidence.
- Multi-digit mode needs digits that do not touch each other.
- Photos with heavy shadows or very thin strokes can fail (global Otsu thresholding).
- MNIST mostly contains Western-style digits; other writing styles may be less accurate.

## Future work
Noise and stroke-thickness augmentation, a "not a digit" reject class, EMNIST for letters, CRNN/CTC for connected handwriting, adaptive thresholding for photos, TensorFlow Lite export.

## Tech stack
Python, TensorFlow/Keras, NumPy, scikit-learn, OpenCV, Matplotlib, Streamlit

## Run locally
```bash
git clone https://github.com/vizaallurinitheeshareddy/handwritten-digit-recognition.git
cd handwritten-digit-recognition
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python train.py                  # trains CNN, saves model + plots
python baselines.py              # compares with classic ML
python robustness.py             # stress tests
streamlit run app.py
```
Python 3.10 to 3.12 is recommended (TensorFlow does not support newer versions yet).

## Project structure
```
├── app.py            # Streamlit web app
├── train.py          # CNN training + evaluation + plots
├── baselines.py      # Logistic Regression / Random Forest / SVM comparison
├── robustness.py     # rotation / shift / noise tests
├── INTERVIEW_QA.md   # interview preparation notes
├── models/           # saved CNN
└── assets/           # plots and metrics
```
