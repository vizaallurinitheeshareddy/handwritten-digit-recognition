"""Step 1: Train a CNN on MNIST, evaluate it, and save model + plots + metrics."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report
import tensorflow as tf
from tensorflow.keras import layers, models

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ---------- 1. Load data ----------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
print("Train:", x_train.shape, "Test:", x_test.shape)

# Save a picture of sample digits + class distribution (for README)
fig, axes = plt.subplots(2, 10, figsize=(12, 3))
for d in range(10):
    idx = np.where(y_train == d)[0][:2]
    for r, i in enumerate(idx):
        axes[r, d].imshow(x_train[i], cmap="gray")
        axes[r, d].axis("off")
        if r == 0:
            axes[r, d].set_title(str(d))
plt.suptitle("MNIST samples")
plt.savefig("assets/sample_digits.png", dpi=150, bbox_inches="tight")
plt.close()

plt.figure(figsize=(6, 3))
counts = np.bincount(y_train)
plt.bar(range(10), counts)
plt.xticks(range(10)); plt.title("Training set class distribution")
plt.xlabel("Digit"); plt.ylabel("Images")
plt.savefig("assets/class_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

# ---------- 2. Preprocess ----------
x_train = (x_train.astype("float32") / 255.0)[..., None]
x_test = (x_test.astype("float32") / 255.0)[..., None]

# ---------- 3. Model ----------
model = models.Sequential([
    layers.Input(shape=(28, 28, 1)),
    # Augmentation (only active during training) -> helps with messy real handwriting
    layers.RandomRotation(0.08),
    layers.RandomZoom(0.1),
    layers.RandomTranslation(0.1, 0.1),
    layers.Conv2D(32, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Conv2D(64, 3, activation="relu"),
    layers.BatchNormalization(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Dropout(0.25),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),
    layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

# ---------- 4. Train ----------
history = model.fit(
    x_train, y_train,
    validation_split=0.1,
    epochs=20,
    batch_size=128,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)],
)

# ---------- 5. Evaluate on the untouched test set ----------
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
probs = model.predict(x_test, verbose=0)
y_pred = np.argmax(probs, axis=1)
print(f"\nTest accuracy: {test_acc:.4f}")
print(classification_report(y_test, y_pred, digits=4))
report = classification_report(y_test, y_pred, output_dict=True)

metrics = {
    "test_accuracy": float(test_acc),
    "test_loss": float(test_loss),
    "epochs_trained": len(history.history["loss"]),
    "parameters": int(model.count_params()),
    "per_class": {str(d): {k: round(report[str(d)][k], 4) for k in ("precision", "recall", "f1-score")}
                  for d in range(10)},
}
with open("assets/cnn_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# ---------- 6. Save model and plots ----------
model.save("models/mnist_cnn.keras")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="train")
plt.plot(history.history["val_accuracy"], label="validation")
plt.title("Accuracy"); plt.xlabel("Epoch"); plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.title("Loss"); plt.xlabel("Epoch"); plt.legend()
plt.tight_layout()
plt.savefig("assets/training_curves.png", dpi=150)
plt.close()

fig, ax = plt.subplots(figsize=(7, 7))
ConfusionMatrixDisplay(confusion_matrix(y_test, y_pred)).plot(ax=ax, cmap="Blues", colorbar=False)
plt.title(f"Confusion Matrix (test accuracy = {test_acc:.2%})")
plt.savefig("assets/confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.close()

# Error analysis: show images the model got wrong
wrong = np.where(y_pred != y_test)[0][:16]
fig, axes = plt.subplots(2, 8, figsize=(14, 4))
for ax, i in zip(axes.ravel(), wrong):
    ax.imshow(x_test[i].squeeze(), cmap="gray")
    ax.set_title(f"true {y_test[i]} / pred {y_pred[i]}", fontsize=9)
    ax.axis("off")
plt.suptitle("Misclassified test images")
plt.savefig("assets/misclassified.png", dpi=150, bbox_inches="tight")
plt.close()

print("Saved: model, metrics and plots in models/ and assets/")
