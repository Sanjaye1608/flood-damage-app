"""Small NumPy/Pillow multimodal classifier used by the FloodWatch API."""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image

LABELS = ["No damage", "Mild", "Severe"]
TEXT_SIZE = 512
IMAGE_SIZE = (16, 16)
FEATURE_SIZE = IMAGE_SIZE[0] * IMAGE_SIZE[1] * 3 + 3 * 16 + TEXT_SIZE
TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def feature_vector(image, text):
    if isinstance(image, Image.Image):
        pil = image.convert("RGB")
    else:
        pil = Image.open(image).convert("RGB")
    pixels = np.asarray(pil.resize(IMAGE_SIZE), dtype=np.float32) / 255.0
    image_features = pixels.reshape(-1)
    histograms = []
    full = np.asarray(pil.resize((64, 64)), dtype=np.uint8)
    for channel in range(3):
        hist, _ = np.histogram(full[:, :, channel], bins=16, range=(0, 256), density=False)
        histograms.extend((hist / max(1, hist.sum())).astype(np.float32))
    text_features = np.zeros(TEXT_SIZE, dtype=np.float32)
    tokens = TOKEN_RE.findall((text or "").lower())
    terms = tokens + [tokens[i] + "_" + tokens[i + 1] for i in range(len(tokens) - 1)]
    for term in terms:
        digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little") % TEXT_SIZE
        text_features[index] += 1.0
    if terms:
        text_features /= len(terms)
    return np.concatenate((image_features, np.asarray(histograms, dtype=np.float32), text_features))


class FloodClassifier:
    def __init__(self, model_path, metadata_path):
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.weights = None
        self.bias = None
        self.temperature = 1.0
        self.metadata = {}
        self.error = "Trained multimodal model is missing."

    def load(self):
        if not self.model_path.is_file() or not self.metadata_path.is_file():
            return False
        try:
            data = np.load(self.model_path)
            weights, bias = data["weights"], data["bias"]
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            if metadata.get("labels") != LABELS or weights.shape != (FEATURE_SIZE, len(LABELS)):
                raise ValueError("Model labels or feature layout do not match this app.")
            self.weights, self.bias, self.metadata = weights, bias, metadata
            self.temperature = max(1.0, float(metadata.get("temperature", 1.0)))
            self.error = None
            return True
        except Exception as exc:
            self.error = str(exc)
            self.weights = self.bias = None
            return False

    def predict(self, image, text):
        if self.weights is None:
            raise RuntimeError(self.error or "Model is not loaded.")
        features = feature_vector(image, text)
        logits = (features @ self.weights + self.bias) / self.temperature
        logits -= logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        winner = int(probabilities.argmax())
        return LABELS[winner], probabilities
