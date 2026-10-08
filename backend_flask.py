"""Multimodal flood-severity API backed by a local labeled post dataset."""
import csv
import os
import re
from pathlib import Path

from flask import Flask, jsonify, request
from werkzeug.utils import secure_filename
from PIL import Image

from flood_classifier import FloodClassifier, LABELS

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "multimodalmodel.npz"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
MANIFEST_PATH = ROOT / "data" / "multimodal_manifest.csv"
MAX_IMAGE_BYTES = 16 * 1024 * 1024
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp", "tif", "tiff"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_IMAGE_BYTES
try:
    from flask_cors import CORS
    CORS(app)
except ImportError:
    pass

classifier = FloodClassifier(MODEL_PATH, METADATA_PATH)


def load_model_assets():
    classifier.load()


@app.errorhandler(413)
def image_too_large(_error):
    return jsonify({"error": "Image is too large. Maximum size is 16 MB."}), 413


@app.get("/")
def index():
    return jsonify({"name": "Satellite + Dataset Post Flood Severity API", "status": "ok", "model_ready": classifier.weights is not None, "dataset_search_ready": MANIFEST_PATH.is_file()})


@app.get("/health")
def health():
    metadata = classifier.metadata
    return jsonify({
        "status": "healthy",
        "model_ready": classifier.weights is not None,
        "model_error": classifier.error,
        "dataset_search_ready": MANIFEST_PATH.is_file(),
        "labels": LABELS,
        "training_rows": metadata.get("training_rows"),
        "validation_accuracy": metadata.get("validation_accuracy"),
        "model_notice": "Demo model trained on social-media disaster photos, not satellite images. Satellite performance is not validated.",
    })


@app.post("/tweets/search")
def search_tweets():
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    if len(query) < 2:
        return jsonify({"error": "Enter at least two characters to search the local disaster-post dataset."}), 400
    if len(query) > 450:
        return jsonify({"error": "Search query is too long."}), 400
    if not MANIFEST_PATH.is_file():
        return jsonify({"error": "The local post dataset is missing. Run python fetch_crisismmd.py . --per-class 300 from the project folder."}), 503

    terms = re.findall(r"[a-z0-9]+", query.lower())
    matches = []
    try:
        with MANIFEST_PATH.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                text = (row.get("tweet_text") or "").strip()
                event = (row.get("event_name") or "").replace("_", " ")
                searchable = f"{text} {event}".lower()
                hit_count = sum(term in searchable for term in terms)
                if hit_count:
                    matches.append((hit_count, query.lower() in searchable, row))
    except (OSError, csv.Error) as error:
        return jsonify({"error": f"Could not read the local post dataset: {error}"}), 500
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    posts = []
    for _hit_count, _exact, row in matches[:25]:
        event = (row.get("event_name") or "disaster dataset").replace("_", " ").title()
        post_id = row.get("tweet_id", "")
        posts.append({
            "id": post_id or row.get("image_path", ""),
            "text": row.get("tweet_text", ""), "author": f"CrisisMMD · {event}",
            "username": "", "created_at": "",
            "url": f"https://x.com/i/status/{post_id}" if post_id else "",
            "source": "Labeled dataset post",
        })
    return jsonify({"posts": posts, "count": len(posts), "query": query, "source": "QCRI CrisisMMD local dataset"})


@app.post("/predict")
def predict():
    image_file = request.files.get("image")
    tweet_text = (request.form.get("tweet_text") or request.form.get("text") or "").strip()
    tweet_url = (request.form.get("tweet_url") or "").strip()
    if not image_file or not image_file.filename:
        return jsonify({"error": "Choose a satellite image before analysis."}), 400
    extension = Path(secure_filename(image_file.filename)).suffix.lower().lstrip(".")
    if extension not in ALLOWED_EXTENSIONS:
        return jsonify({"error": "Choose a JPG, PNG, WebP, or TIFF image."}), 400
    if not tweet_text:
        return jsonify({"error": "Search for or enter a flood-related X post before analysis."}), 400
    if classifier.weights is None:
        return jsonify({"error": classifier.error or "The multimodal model is not installed.", "model_ready": False}), 503
    try:
        image_file.stream.seek(0)
        with Image.open(image_file.stream) as image:
            predicted_class, scores = classifier.predict(image, tweet_text)
        winner = LABELS.index(predicted_class)
    except Exception as error:
        return jsonify({"error": f"Could not analyze this image and post: {error}"}), 422
    return jsonify({
        "predicted_class": predicted_class,
        "confidence": round(float(scores[winner]), 4),
        "all_scores": {label: round(float(score), 4) for label, score in zip(LABELS, scores)},
        "method": "crisis_mmd_multimodal_baseline",
        "tweet_url": tweet_url,
        "notice": "Demo estimate trained on CrisisMMD social-media photos and posts; satellite imagery is outside its training domain. Not validated for operational flood response.",
    })


if __name__ == "__main__":
    load_model_assets()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", "5000")), debug=False)
