"""A small neural network written in NumPy."""
import os

import numpy as np


def prepare(images):
    return images.reshape(len(images), -1).astype(np.float32) / 255 - 0.5


def predict(model, x):
    """Network: 1024 pixels -> 64 -> 32 -> 1 steering value."""
    w1, b1, w2, b2, w3, b3 = model
    h1 = np.maximum(0, x @ w1 + b1)
    h2 = np.maximum(0, h1 @ w2 + b2)
    return np.tanh(h2 @ w3 + b3), h1, h2


def train(epochs=30, data_path="data.npz", model_path="models/model.npz"):
    rng = np.random.default_rng(1)
    if not os.path.exists(data_path):
        raise SystemExit(f"{data_path} not found. Run: python main.py collect")
    data = np.load(data_path)
    images, y = data["images"], data["labels"][:, None]
    # Mirror every image (and its steering) to balance left and right turns.
    x = prepare(np.concatenate([images, images[:, :, ::-1]]))
    y = np.concatenate([y, -y])
    order = rng.permutation(len(x))
    cut = int(0.9 * len(x))
    tr, va = order[:cut], order[cut:]

    model = []
    for n_in, n_out in [(1024, 64), (64, 32), (32, 1)]:
        model += [(rng.standard_normal((n_in, n_out)) * np.sqrt(2 / n_in)).astype(np.float32),
                  np.zeros(n_out, np.float32)]
    m = [np.zeros_like(p) for p in model]
    v = [np.zeros_like(p) for p in model]
    t = 0
    for epoch in range(1, epochs + 1):
        rng.shuffle(tr)
        for s in range(0, len(tr), 64):
            b = tr[s:s + 64]
            out, h1, h2 = predict(model, x[b])
            d3 = 2 * (out - y[b]) / len(b) * (1 - out ** 2)
            d2 = (d3 @ model[4].T) * (h2 > 0)
            d1 = (d2 @ model[2].T) * (h1 > 0)
            grads = [x[b].T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
            t += 1
            for k, g in enumerate(grads):  # Adam optimiser
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                model[k] -= 0.001 * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        tr_loss = np.mean((predict(model, x[tr])[0] - y[tr]) ** 2)
        va_loss = np.mean((predict(model, x[va])[0] - y[va]) ** 2)
        print(f"epoch {epoch:2d}  train loss {tr_loss:.4f}  validation loss {va_loss:.4f}")
    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
    np.savez(model_path, *model)
    print(f"Saved {model_path}")


def load(model_path="models/model.npz"):
    if not os.path.exists(model_path):
        raise SystemExit(f"{model_path} not found. Run: python main.py train")
    saved = np.load(model_path)
    return [saved[f"arr_{i}"] for i in range(6)]
