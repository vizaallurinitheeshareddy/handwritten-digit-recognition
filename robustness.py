"""Step 3: Test how the CNN behaves when images are rotated, shifted or noisy."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from scipy import ndimage

model = tf.keras.models.load_model("models/mnist_cnn.keras")
(_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
x_test = x_test.astype("float32") / 255.0
x_test, y_test = x_test[:3000], y_test[:3000]
rng = np.random.default_rng(42)


def accuracy(images):
    p = model.predict(images[..., None], verbose=0)
    return float((np.argmax(p, axis=1) == y_test).mean())


tests = {"Original": x_test}
for angle in (-20, -10, 10, 20):
    tests[f"Rotate {angle}°"] = np.stack([ndimage.rotate(im, angle, reshape=False, order=1) for im in x_test])
tests["Shift 3px right"] = np.stack([ndimage.shift(im, (0, 3), order=1) for im in x_test])
tests["Shift 3px down"] = np.stack([ndimage.shift(im, (3, 0), order=1) for im in x_test])
for s in (0.2, 0.4):
    tests[f"Gaussian noise σ={s}"] = np.clip(x_test + rng.normal(0, s, x_test.shape), 0, 1).astype("float32")

results = {name: round(accuracy(imgs) * 100, 2) for name, imgs in tests.items()}
for k, v in results.items():
    print(f"{k:22s} {v}%")
with open("assets/robustness.json", "w") as f:
    json.dump(results, f, indent=2)

plt.figure(figsize=(10, 4))
plt.bar(results.keys(), results.values(), color="#F58518")
plt.xticks(rotation=45, ha="right"); plt.ylabel("Accuracy (%)")
plt.ylim(max(0, min(results.values()) - 5), 100.5)
plt.title("Robustness of the CNN to image perturbations")
plt.tight_layout()
plt.savefig("assets/robustness.png", dpi=150)
print("Saved assets/robustness.png")
