"""PoultryDetect — Transfer Learning Poultry Disease Classification Web App.

Preserves the original Flask + TensorFlow/Keras (MobileNetV2) inference pipeline
while adding robust validation, structured veterinary guidance, scan history,
sample-image testing, REST APIs, security headers, and clean error handling.
"""

from __future__ import annotations

import json
import logging
import os
import re
import secrets
import threading
import time
import uuid
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from flask import Flask, jsonify, render_template, request, url_for
from PIL import Image, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from disease_data import CLASS_LABELS, DISEASE_CATALOG, DISEASE_LIST, TREATMENT_ADVICE

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
TEMPLATE_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"
UPLOADS_DIR = STATIC_DIR / "uploads"
INSTANCE_DIR = BASE_DIR / "instance"

HISTORY_FILE = INSTANCE_DIR / "scan_history.json"
CONTACT_FILE = INSTANCE_DIR / "contact_messages.json"
MAX_HISTORY_ITEMS = 50

MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(BASE_DIR / "poultry_disease_model.h5")))
IMG_HEIGHT = 224
IMG_WIDTH = 224

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
NON_SAMPLE_FILES = {"bg.jpg", "logo.jpg"}
MAX_CONTENT_LENGTH = int(os.environ.get("MAX_UPLOAD_BYTES", 10 * 1024 * 1024))  # 10 MB

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("poultrydetect")

app = Flask(
    __name__,
    template_folder=str(TEMPLATE_DIR),
    static_folder=str(STATIC_DIR),
)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

# Thread-safety locks for model loading and JSON persistence
_model_lock = threading.Lock()
_history_lock = threading.Lock()
_contact_lock = threading.Lock()

_model: Any = None
_model_error: str | None = None
_model_load_attempted = False

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
PHONE_RE = re.compile(r"^[0-9+\-\s()]{7,20}$")


# ---------------------------------------------------------------------------
# Helpers: Security Headers, Persistence, Model Loading & Image Processing
# ---------------------------------------------------------------------------
@app.after_request
def add_security_headers(response):
    """Attach baseline defensive HTTP security headers."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    return response


def _read_json_list(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not read %s: %s", path.name, exc)
        return []


def _write_json_list(path: Path, items: list[dict[str, Any]]) -> None:
    INSTANCE_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def save_history_entry(entry: dict[str, Any]) -> None:
    with _history_lock:
        items = _read_json_list(HISTORY_FILE)
        items.insert(0, entry)
        _write_json_list(HISTORY_FILE, items[:MAX_HISTORY_ITEMS])


def get_history_entries() -> list[dict[str, Any]]:
    with _history_lock:
        return _read_json_list(HISTORY_FILE)


def delete_history_entry(entry_id: str) -> bool:
    with _history_lock:
        items = _read_json_list(HISTORY_FILE)
        new_items = [item for item in items if item.get("id") != entry_id]
        if len(new_items) == len(items):
            return False
        _write_json_list(HISTORY_FILE, new_items)
        return True


def clear_history_entries() -> None:
    with _history_lock:
        _write_json_list(HISTORY_FILE, [])


def save_contact_message(msg: dict[str, Any]) -> None:
    with _contact_lock:
        items = _read_json_list(CONTACT_FILE)
        items.insert(0, msg)
        _write_json_list(CONTACT_FILE, items)


def list_sample_images() -> list[dict[str, str]]:
    """Discover existing 224x224 sample images in static/uploads/."""
    if not UPLOADS_DIR.exists():
        return []
    samples: list[dict[str, str]] = []
    label_titles = [
        "Field Sample A",
        "Field Sample B",
        "Field Sample C",
        "Field Sample D",
    ]
    files = sorted(
        f for f in UPLOADS_DIR.iterdir()
        if f.is_file()
        and f.suffix.lower() in ALLOWED_EXTENSIONS
        and f.name.lower() not in NON_SAMPLE_FILES
    )
    for idx, fpath in enumerate(files):
        title = label_titles[idx] if idx < len(label_titles) else f"Sample {idx + 1}"
        samples.append({
            "filename": fpath.name,
            "title": title,
            "url": f"/static/uploads/{fpath.name}",
        })
    return samples


def get_model():
    """Load the Keras model once in a thread-safe manner."""
    global _model, _model_error, _model_load_attempted
    if _model is not None or _model_load_attempted:
        return _model, _model_error

    with _model_lock:
        if _model is not None or _model_load_attempted:
            return _model, _model_error
        _model_load_attempted = True

        if not MODEL_PATH.exists():
            _model_error = f"Model file not found at {MODEL_PATH.name}."
            logger.error(_model_error)
            return None, _model_error

        try:
            import tensorflow as tf  # Imported lazily for faster module import & testability

            _model = tf.keras.models.load_model(str(MODEL_PATH))
            _model_error = None
            logger.info("Loaded model from %s", MODEL_PATH)
        except ImportError:
            _model_error = (
                "TensorFlow is not installed in the active Python environment. "
                "Install dependencies with: pip install -r requirements.txt"
            )
            logger.warning(_model_error)
        except Exception as exc:  # pragma: no cover - runtime safety
            _model_error = "Failed to load the trained classification model."
            logger.exception("Model loading error: %s", exc)

    return _model, _model_error


def is_allowed_filename(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def preprocess_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Validate and preprocess image bytes to (1, 224, 224, 3) float32 in [0, 1]."""
    if not raw_bytes:
        raise ValueError("Uploaded image file is empty.")

    # Verify structural integrity first
    try:
        with Image.open(BytesIO(raw_bytes)) as probe:
            probe.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError("The uploaded file is not a valid image.") from exc

    # Re-open for RGB conversion, resizing, and normalization (matches original training)
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb_img = img.convert("RGB")
            resized = rgb_img.resize((IMG_WIDTH, IMG_HEIGHT))
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            return np.expand_dims(arr, axis=0)
    except Exception as exc:
        raise ValueError("Unable to decode or resize the uploaded image.") from exc


def format_prediction_result(
    probabilities: np.ndarray,
    filename: str,
    inference_ms: float,
    source: str = "upload",
    preview_url: str | None = None,
) -> dict[str, Any]:
    """Convert raw softmax probabilities into a rich structured payload."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    if probs.size != len(CLASS_LABELS):
        raise ValueError("Unexpected model output shape.")

    # Normalize defensively if logits or slight floating-point drift occur
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    top_idx = int(np.argmax(probs))
    predicted_class = CLASS_LABELS[top_idx]
    confidence = round(float(probs[top_idx]) * 100.0, 2)
    info = DISEASE_CATALOG[predicted_class]

    breakdown = []
    for idx, label in enumerate(CLASS_LABELS):
        item_info = DISEASE_CATALOG[label]
        breakdown.append({
            "label": label,
            "probability": round(float(probs[idx]) * 100.0, 2),
            "severity_level": item_info["severity_level"],
            "is_top": idx == top_idx,
        })
    breakdown.sort(key=lambda x: x["probability"], reverse=True)

    entry = {
        "id": uuid.uuid4().hex[:12],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "filename": secure_filename(filename) or "sample.jpg",
        "source": source,
        "preview_url": preview_url,
        "predicted_class": predicted_class,
        "display_result": f"{predicted_class} ({confidence}%)",
        "confidence": confidence,
        "severity": info["severity"],
        "severity_level": info["severity_level"],
        "short_title": info["short_title"],
        "summary": info["summary"],
        "treatment": info["treatment"],
        "immediate_actions": info["immediate_actions"],
        "prevention": info["prevention"],
        "symptoms": info["symptoms"],
        "probabilities": breakdown,
        "inference_ms": round(inference_ms, 1),
    }
    return entry


def run_inference(
    raw_bytes: bytes,
    filename: str,
    source: str = "upload",
    preview_url: str | None = None,
) -> tuple[dict[str, Any] | None, str | None, int]:
    """Validate input, run model prediction, and record history."""
    image_array = preprocess_image_bytes(raw_bytes)
    model, err = get_model()
    if model is None:
        return None, err or "Model is currently unavailable.", 503

    t0 = time.perf_counter()
    preds = model.predict(image_array, verbose=0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    result = format_prediction_result(
        probabilities=preds[0],
        filename=filename,
        inference_ms=elapsed_ms,
        source=source,
        preview_url=preview_url,
    )
    save_history_entry(result)
    return result, None, 200


def validate_contact_payload(data: dict[str, Any]) -> tuple[dict[str, str] | None, list[str]]:
    name = (data.get("name") or "").strip()
    email = (data.get("email") or "").strip()
    phone = (data.get("phone") or "").strip()
    subject = (data.get("subject") or "General Inquiry").strip()
    message = (data.get("message") or "").strip()

    errors: list[str] = []
    if len(name) < 2 or len(name) > 100:
        errors.append("Please enter your full name (2–100 characters).")
    if not EMAIL_RE.match(email) or len(email) > 160:
        errors.append("Please enter a valid email address.")
    if phone and not PHONE_RE.match(phone):
        errors.append("Please enter a valid phone number (7–20 digits).")
    if len(message) < 10 or len(message) > 2000:
        errors.append("Please enter a message between 10 and 2,000 characters.")

    if errors:
        return None, errors

    clean = {
        "id": uuid.uuid4().hex[:10],
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "name": name,
        "email": email,
        "phone": phone,
        "subject": subject[:120] or "General Inquiry",
        "message": message,
    }
    return clean, []


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_err):
    max_mb = MAX_CONTENT_LENGTH // (1024 * 1024)
    msg = f"Image is too large. Maximum allowed file size is {max_mb} MB."
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": msg}), 413
    return render_template(
        "index.html",
        error=msg,
        samples=list_sample_images(),
        history=get_history_entries()[:6],
        disease_count=len(CLASS_LABELS),
        diseases=DISEASE_LIST,
    ), 413


@app.errorhandler(404)
def handle_not_found(_err):
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": "Resource not found."}), 404
    return render_template("404.html"), 404


@app.errorhandler(500)
def handle_server_error(_err):
    if request.path.startswith("/api/"):
        return jsonify({"ok": False, "error": "An internal server error occurred."}), 500
    return render_template("500.html"), 500


# ---------------------------------------------------------------------------
# Page Routes
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    _, model_error = get_model()
    return render_template(
        "index.html",
        samples=list_sample_images(),
        history=get_history_entries()[:10],
        model_ready=model_error is None,
        model_error=model_error,
        disease_count=len(CLASS_LABELS),
        diseases=DISEASE_LIST,
    )


@app.route("/predict", methods=["POST"])
def predict():
    """Preserves classic server-rendered form POST /predict."""
    samples = list_sample_images()
    sample_name = (request.form.get("sample_file") or "").strip()

    try:
        if sample_name:
            safe_name = os.path.basename(sample_name)
            allowed_names = {s["filename"] for s in samples}
            if safe_name not in allowed_names:
                return render_template(
                    "index.html",
                    error="Selected sample image was not found.",
                    samples=samples,
                    history=get_history_entries()[:10],
                    disease_count=len(CLASS_LABELS),
                    diseases=DISEASE_LIST,
                ), 400
            raw_bytes = (UPLOADS_DIR / safe_name).read_bytes()
            result, err, status = run_inference(
                raw_bytes,
                safe_name,
                source="sample",
                preview_url=url_for("static", filename=f"uploads/{safe_name}"),
            )
        else:
            if "file" not in request.files:
                return render_template(
                    "index.html",
                    error="No file uploaded. Please choose a poultry or fecal sample image.",
                    samples=samples,
                    history=get_history_entries()[:10],
                    disease_count=len(CLASS_LABELS),
                    diseases=DISEASE_LIST,
                ), 400
            file = request.files["file"]
            if not file or not file.filename:
                return render_template(
                    "index.html",
                    error="No file selected. Please pick an image before analyzing.",
                    samples=samples,
                    history=get_history_entries()[:10],
                    disease_count=len(CLASS_LABELS),
                    diseases=DISEASE_LIST,
                ), 400
            if not is_allowed_filename(file.filename):
                return render_template(
                    "index.html",
                    error="Unsupported file type. Please upload a JPG, PNG, WebP, or BMP image.",
                    samples=samples,
                    history=get_history_entries()[:10],
                    disease_count=len(CLASS_LABELS),
                    diseases=DISEASE_LIST,
                ), 400
            raw_bytes = file.read()
            result, err, status = run_inference(raw_bytes, file.filename, source="upload")

        if err or result is None:
            return render_template(
                "index.html",
                error=err or "Prediction could not be completed.",
                samples=samples,
                history=get_history_entries()[:10],
                model_ready=False,
                disease_count=len(CLASS_LABELS),
                diseases=DISEASE_LIST,
            ), status

        return render_template(
            "index.html",
            disease=result["display_result"],
            treatment=result["treatment"],
            result=result,
            samples=samples,
            history=get_history_entries()[:10],
            model_ready=True,
            disease_count=len(CLASS_LABELS),
        )
    except ValueError as exc:
        return render_template(
            "index.html",
            error=str(exc),
            samples=samples,
            history=get_history_entries()[:10],
            disease_count=len(CLASS_LABELS),
        ), 400
    except Exception as exc:
        logger.exception("Unexpected error during /predict: %s", exc)
        return render_template(
            "index.html",
            error="Something went wrong while analyzing the image. Please try another file.",
            samples=samples,
            history=get_history_entries()[:10],
            disease_count=len(CLASS_LABELS),
        ), 500


@app.route("/diseases")
def diseases():
    return render_template("diseases.html", diseases=DISEASE_LIST)


@app.route("/about")
def about():
    return render_template("about.html", diseases=DISEASE_LIST)


@app.route("/contact", methods=["GET", "POST"])
def contact():
    if request.method == "POST":
        clean, errors = validate_contact_payload(request.form)
        if errors:
            return render_template(
                "contact.html",
                errors=errors,
                form_data=request.form,
            ), 400
        save_contact_message(clean)
        return render_template("contact.html", success=True, submitted_name=clean["name"])
    return render_template("contact.html", form_data={})


# ---------------------------------------------------------------------------
# JSON API Routes
# ---------------------------------------------------------------------------
@app.route("/api/health")
def api_health():
    model, err = get_model()
    return jsonify({
        "ok": True,
        "service": "PoultryDetect",
        "model_loaded": model is not None,
        "model_file": MODEL_PATH.name,
        "model_exists": MODEL_PATH.exists(),
        "model_error": err,
        "classes": CLASS_LABELS,
        "input_size": [IMG_WIDTH, IMG_HEIGHT],
        "max_upload_mb": MAX_CONTENT_LENGTH // (1024 * 1024),
    })


@app.route("/api/diseases")
def api_diseases():
    return jsonify({"ok": True, "diseases": DISEASE_LIST})


@app.route("/api/samples")
def api_samples():
    return jsonify({"ok": True, "samples": list_sample_images()})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    """Async JSON prediction endpoint supporting file uploads or repo sample images."""
    samples = list_sample_images()
    sample_name = (request.form.get("sample_file") or "").strip()
    if not sample_name and request.is_json:
        sample_name = ((request.get_json(silent=True) or {}).get("sample_file") or "").strip()

    try:
        if sample_name:
            safe_name = os.path.basename(sample_name)
            allowed_names = {s["filename"] for s in samples}
            if safe_name not in allowed_names:
                return jsonify({"ok": False, "error": "Selected sample image was not found."}), 400
            raw_bytes = (UPLOADS_DIR / safe_name).read_bytes()
            result, err, status = run_inference(
                raw_bytes,
                safe_name,
                source="sample",
                preview_url=url_for("static", filename=f"uploads/{safe_name}"),
            )
        else:
            if "file" not in request.files:
                return jsonify({"ok": False, "error": "No image file provided."}), 400
            file = request.files["file"]
            if not file or not file.filename:
                return jsonify({"ok": False, "error": "No file selected."}), 400
            if not is_allowed_filename(file.filename):
                return jsonify({
                    "ok": False,
                    "error": "Unsupported file type. Upload JPG, PNG, WebP, or BMP.",
                }), 400
            raw_bytes = file.read()
            result, err, status = run_inference(raw_bytes, file.filename, source="upload")

        if err or result is None:
            return jsonify({"ok": False, "error": err or "Model unavailable."}), status

        return jsonify({"ok": True, "result": result})
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        logger.exception("Unexpected error during /api/predict: %s", exc)
        return jsonify({
            "ok": False,
            "error": "Unable to process this image right now. Please try again.",
        }), 500


@app.route("/api/history", methods=["GET"])
def api_history():
    query = (request.args.get("q") or "").strip().lower()
    filter_class = (request.args.get("class") or "").strip()
    items = get_history_entries()
    if filter_class and filter_class.lower() != "all":
        items = [i for i in items if i.get("predicted_class", "").lower() == filter_class.lower()]
    if query:
        items = [
            i for i in items
            if query in i.get("filename", "").lower()
            or query in i.get("predicted_class", "").lower()
            or query in i.get("treatment", "").lower()
        ]
    return jsonify({"ok": True, "items": items, "total": len(items)})


@app.route("/api/history/<entry_id>", methods=["DELETE"])
def api_delete_history(entry_id: str):
    if not re.match(r"^[a-f0-9]{6,24}$", entry_id):
        return jsonify({"ok": False, "error": "Invalid history entry ID."}), 400
    deleted = delete_history_entry(entry_id)
    if not deleted:
        return jsonify({"ok": False, "error": "History entry not found."}), 404
    return jsonify({"ok": True})


@app.route("/api/history/clear", methods=["POST"])
def api_clear_history():
    clear_history_entries()
    return jsonify({"ok": True})


@app.route("/api/contact", methods=["POST"])
def api_contact():
    payload = request.get_json(silent=True) if request.is_json else request.form
    clean, errors = validate_contact_payload(payload or {})
    if errors:
        return jsonify({"ok": False, "errors": errors, "error": errors[0]}), 400
    save_contact_message(clean)
    return jsonify({
        "ok": True,
        "message": f"Thank you, {clean['name']}. Your message has been received.",
        "id": clean["id"],
    }), 201


if __name__ == "__main__":
    debug_mode = os.environ.get("FLASK_DEBUG", "false").lower() in ("1", "true", "yes")
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)