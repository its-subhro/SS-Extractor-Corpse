"""
Debug version of main.py - logs raw OCR per field to server console
"""
import logging
import os
import cv2
import numpy as np
from flask import Flask, jsonify, request

from blue_row_detector import find_blue_row
from field_extractor import extract_fields, init_ocr, _paddle_scan_row
from header_detector import get_column_map
from parser import merge, parse_detailed, parse_summary

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

ocr = init_ocr()


def _load_image(file_storage) -> np.ndarray:
    data = file_storage.read()
    arr  = np.frombuffer(data, dtype=np.uint8)
    img  = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not decode image: {file_storage.filename!r}")
    return img


@app.route("/", methods=["GET"])
def index():
    return app.send_static_file("index.html")


@app.route("/extract", methods=["POST"])
def extract():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No files uploaded."}), 400

    detailed_raw = {}
    summary_raw  = {}
    player_rank  = 0
    errors       = []

    for f in files:
        try:
            img = _load_image(f)
        except ValueError as e:
            errors.append(str(e)); continue
        try:
            blue = find_blue_row(img)
            stype, cols = get_column_map(img)
            raw = extract_fields(img, stype, cols, blue, ocr=ocr) if stype != "unknown" else {}
            rank = blue["player_rank_in_team"]
            log.info("FILE=%s screen=%s rank=%s raw=%s", f.filename, stype, rank, raw)
        except Exception as e:
            log.exception("Error on %s", f.filename)
            errors.append(f"{f.filename}: {e}"); continue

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


@app.route("/debug", methods=["POST"])
def debug():
    files = request.files.getlist("images")
    if not files:
        return jsonify({"error": "No files uploaded."}), 400

    output = []
    for f in files:
        try:
            img = _load_image(f)
            h, w = img.shape[:2]
            blue  = find_blue_row(img)
            stype, cols = get_column_map(img)
            y_top = blue["y_top"]
            y_bot = blue["y_bottom"]

            # Show every raw PaddleOCR detection in the player row, before
            # column assignment, so mis-assignments are easy to diagnose.
            detections = _paddle_scan_row(img, y_top, y_bot, ocr)
            row_detections = [
                {
                    "text": d["text"],
                    "conf": round(d["conf"], 3),
                    "cx":   round(d["cx"], 1),
                    "cy":   round(d["cy"], 1),
                }
                for d in detections
            ]

            raw = extract_fields(img, stype, cols, blue, ocr=ocr) if stype != "unknown" else {}
            output.append({
                "file":           f.filename,
                "size":           f"{w}x{h}",
                "screen_type":    stype,
                "player_rank":    blue["player_rank_in_team"],
                "blue_row_y":     f"{y_top}-{y_bot}",
                "columns":        {k: f"{v} ({v/w:.3f}w)" for k,v in sorted(cols.items(), key=lambda kv: kv[1])},
                "raw_ocr":        raw,
                "row_detections": row_detections,
            })
        except Exception as e:
            output.append({"file": f.filename, "error": str(e)})

    return jsonify(output), 200



@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8000)), debug=False)