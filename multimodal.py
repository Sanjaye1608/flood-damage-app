"""Train the lightweight paired image/post classifier from the CrisisMMD manifest."""
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from flood_classifier import FEATURE_SIZE, LABELS, feature_vector

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "data" / "multimodal_manifest.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "multimodalmodel.npz"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


def read_examples():
    if not MANIFEST.is_file():
        raise SystemExit(f"Missing {MANIFEST}. Run fetch_crisismmd.py first.")
    features, labels, events = [], [], []
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            label = row.get("label", "").strip()
            image_path = (ROOT / row.get("image_path", "")).resolve()
            text = row.get("tweet_text", "").strip()
            if label not in LABELS or not text or not image_path.is_file():
                continue
            try:
                with Image.open(image_path) as image:
                    features.append(feature_vector(image, text))
                labels.append(LABELS.index(label))
                events.append(row.get("event_name", ""))
            except Exception as exc:
                print(f"Skipping unreadable image {image_path}: {exc}")
    return np.asarray(features, dtype=np.float32), np.asarray(labels, dtype=np.int64), events


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=1, keepdims=True)


def train(features, labels, epochs=260):
    rng = np.random.default_rng(4107)
    train_ids, valid_ids = [], []
    for label in range(len(LABELS)):
        ids = np.flatnonzero(labels == label)
        rng.shuffle(ids)
        cut = max(1, int(len(ids) * 0.8))
        train_ids.extend(ids[:cut])
        valid_ids.extend(ids[cut:])
    train_ids, valid_ids = np.asarray(train_ids), np.asarray(valid_ids)
    x_train, y_train = features[train_ids], labels[train_ids]
    x_valid, y_valid = features[valid_ids], labels[valid_ids]
    mean, scale = x_train.mean(axis=0), x_train.std(axis=0)
    scale[scale < 1e-6] = 1.0
    x_train, x_valid = (x_train - mean) / scale, (x_valid - mean) / scale
    counts = np.bincount(y_train, minlength=len(LABELS)).astype(np.float32)
    weights_by_class = len(y_train) / (len(LABELS) * counts)
    weights, bias = np.zeros((FEATURE_SIZE, len(LABELS)), np.float32), np.zeros(len(LABELS), np.float32)
    m_w, v_w = np.zeros_like(weights), np.zeros_like(weights)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)
    beta1, beta2, lr, eps = 0.9, 0.999, 0.025, 1e-8
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(y_train))
        for start in range(0, len(order), 48):
            ids = order[start:start + 48]
            xb, yb = x_train[ids], y_train[ids]
            probs = softmax(xb @ weights + bias)
            probs[np.arange(len(ids)), yb] -= 1.0
            probs *= weights_by_class[yb, None] / len(ids)
            grad_w = xb.T @ probs + 0.001 * weights
            grad_b = probs.sum(axis=0)
            step += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * (grad_b * grad_b)
            weights -= lr * (m_w / (1 - beta1 ** step)) / (np.sqrt(v_w / (1 - beta2 ** step)) + eps)
            bias -= lr * (m_b / (1 - beta1 ** step)) / (np.sqrt(v_b / (1 - beta2 ** step)) + eps)
        if epoch in (0, 24, 74, 149, epochs - 1):
            val = softmax(x_valid @ weights + bias)
            acc = float((val.argmax(axis=1) == y_valid).mean()) if len(y_valid) else float("nan")
            print(f"epoch {epoch + 1}/{epochs}, validation accuracy {acc:.3f}", flush=True)
    return weights, bias, mean, scale, x_valid, y_valid


def main():
    x, y, events = read_examples()
    counts = {name: int((y == i).sum()) for i, name in enumerate(LABELS)}
    if min(counts.values()) < 30:
        raise SystemExit(f"Need at least 30 valid paired examples per class; found {counts}")
    print(f"Training on {len(y)} image/post pairs: {counts}", flush=True)
    weights, bias, mean, scale, x_valid, y_valid = train(x, y)
    # Fold standardization into the first affine transform for deployment.
    deployed_weights = weights / scale[:, None]
    deployed_bias = bias - (mean / scale) @ weights
    validation_logits = x_valid @ weights + bias
    temperature_candidates = np.geomspace(1.0, 100.0, 250)
    temperature_losses = []
    for temperature in temperature_candidates:
        probs = softmax(validation_logits / temperature)
        temperature_losses.append(float(-np.log(np.maximum(probs[np.arange(len(y_valid)), y_valid], 1e-9)).mean()))
    temperature = float(temperature_candidates[int(np.argmin(temperature_losses))])
    validation_probs = softmax(validation_logits)
    validation_accuracy = float((validation_probs.argmax(axis=1) == y_valid).mean())
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL_PATH, weights=deployed_weights.astype(np.float32), bias=deployed_bias.astype(np.float32))
    (ROOT / "models" / "model_metadata.json").write_text(json.dumps({
        "labels": LABELS,
        "training_rows": int(len(y)),
        "class_counts": counts,
        "validation_rows": int(len(y_valid)),
        "validation_accuracy": round(validation_accuracy, 4),
        "temperature": round(temperature, 4),
        "training_source": "QCRI CrisisMMD v2.0 damage severity subset",
        "training_license": "CC-BY-NC-SA-4.0",
        "training_domain": "social-media disaster photographs and paired posts; not satellite imagery",
        "events": sorted(set(events)),
        "image_features": "16x16 RGB pixels and 16-bin per-channel color histograms",
        "text_features": "hashed unigram and bigram counts",
    }, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH}; held-out validation accuracy {validation_accuracy:.3f}", flush=True)


if __name__ == "__main__":
    main()
