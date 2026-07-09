"""
Debug version of main.py - logs raw OCR per field to server console
"""
import logging
import os
import secrets
from functools import wraps
import urllib.request


import cv2
import numpy as np
from dotenv import load_dotenv
from flask import Flask, jsonify, request

from blue_row_detector import find_blue_row
from field_extractor import extract_fields, init_ocr, _paddle_scan_row
from header_detector import get_column_map
from parser import merge, parse_detailed, parse_summary

load_dotenv()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

API_KEY = os.environ.get("API_KEY")

ocr = init_ocr()


def require_api_key(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get("Authorization", "")
        provided = auth_header[len("Bearer "):] if auth_header.startswith("Bearer ") else ""
        if not API_KEY or not secrets.compare_digest(provided, API_KEY):
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated


def _load_image(file_storage) -> np.ndarray:
    data = file_storage.read()
    arr  = np.frombuffer(data, dtype=np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {file_storage.filename!r}")
    return img

def _load_image_from_url(url: str) -> np.ndarray:
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/58.0.3029.110 Safari/537.3"}
        )
        with urllib.request.urlopen(req, timeout=15) as response:
            data = response.read()
        arr = np.frombuffer(data, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Could not decode image bytes")
        return img
    except Exception as e:
        raise ValueError(f"Failed to load image from URL: {url} (Error: {e})")



@app.route("/", methods=["GET"])
def index():
    return app.send_static_file("index.html")


@app.route("/extract", methods=["POST"])
@require_api_key
def extract():
    # 1. Check for files first
    files = request.files.getlist("images")
    files = [f for f in files if f.filename]

    # 2. Check for URLs if no files
    urls = []
    if not files:
        data = request.get_json(silent=True) or {}
        urls = data.get("images", [])
        if not urls:
            urls = request.values.getlist("images")

    detailed_raw = {}
    summary_raw  = {}
    player_rank  = 0
    errors       = []

    items_to_process = []
    if files:
        for f in files:
            items_to_process.append((f.filename, lambda file=f: _load_image(file)))
    elif urls:
        for url in urls:
            items_to_process.append((url, lambda u=url: _load_image_from_url(u)))
    else:
        return jsonify({"error": "No images provided. Please upload files (multipart/form-data) or provide image URLs (JSON list or query parameter)."}), 400

    for identifier, load_fn in items_to_process:
        try:
            img = load_fn()
        except ValueError as e:
            errors.append(str(e)); continue
        try:
            blue = find_blue_row(img)
            stype, cols = get_column_map(img)
            raw = extract_fields(img, stype, cols, blue, ocr=ocr) if stype != "unknown" else {}
            rank = blue["player_rank_in_team"]
            log.info("identifier=%s screen=%s rank=%s raw=%s", identifier, stype, rank, raw)
        except Exception as e:
            log.exception("Error processing %s", identifier)
            errors.append(f"{identifier}: {e}"); continue

        if stype == "detailed":
            detailed_raw = raw; player_rank = rank
        elif stype == "summary":
            summary_raw = raw
            if not player_rank: player_rank = rank

    if not detailed_raw and not summary_raw:
        return jsonify({"error": "Could not extract data.", "details": errors}), 422

    result = merge(
        parse_detailed(detailed_raw) if detailed_raw else {},
        parse_summary(summary_raw)   if summary_raw  else {},
        player_rank
    )
    if errors:
        result["warnings"] = errors
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)