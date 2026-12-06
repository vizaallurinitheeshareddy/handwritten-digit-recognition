"""Step 2: Compare classic ML models with the CNN (answers 'why a CNN?')."""
import json, os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

SVM_TRAIN_SAMPLES = 20000   # SVM is slow on 60k images; set to 60000 if you have time

(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train.reshape(len(x_train), -1) / 255.0
x_test = x_test.reshape(len(x_test), -1) / 255.0

candidates = {
    "Logistic Regression": (LogisticRegression(max_iter=200), len(x_train)),
    "Random Forest": (RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42), len(x_train)),
    "SVM (RBF kernel)": (SVC(kernel="rbf", C=5, gamma="scale"), SVM_TRAIN_SAMPLES),
}

rows = []
for name, (clf, n) in candidates.items():
    print(f"Training {name} on {n} images ...")
    t = time.time()
    clf.fit(x_train[:n], y_train[:n])
    acc = clf.score(x_test, y_test)
    rows.append({"Model": name, "Test accuracy (%)": round(acc * 100, 2),
                 "Train time (s)": round(time.time() - t, 1)})
    print(f"  accuracy = {acc:.4f}")

if os.path.exists("assets/cnn_metrics.json"):
    with open("assets/cnn_metrics.json") as f:
        cnn = json.load(f)
    rows.append({"Model": "CNN (ours)", "Test accuracy (%)": round(cnn["test_accuracy"] * 100, 2),
                 "Train time (s)": None})
else:
    print("Run train.py first to include the CNN in the comparison.")

df = pd.DataFrame(rows)
print(df.to_string(index=False))
with open("assets/model_comparison.json", "w") as f:
    json.dump(rows, f, indent=2)

plt.figure(figsize=(8, 4))
bars = plt.bar(df["Model"], df["Test accuracy (%)"], color="#4C78A8")
plt.ylim(min(df["Test accuracy (%)"]) - 2, 100)
for b, v in zip(bars, df["Test accuracy (%)"]):
    plt.text(b.get_x() + b.get_width() / 2, v + 0.1, f"{v}%", ha="center")
plt.ylabel("Test accuracy (%)"); plt.title("Model comparison on MNIST")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig("assets/model_comparison.png", dpi=150)
print("Saved assets/model_comparison.png")
