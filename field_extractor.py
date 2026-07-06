"""
Step 3 — Field Extractor  (v8 — PaddleOCR backend)

Replaces all Tesseract calls with PaddleOCR.

Key advantages over Tesseract:
- Deep-learning based: handles game fonts, low-contrast, colored text natively
- No manual crop tuning needed — detects text regions automatically
- One model load at startup, then fast inference per request
- Free and runs fully locally

Architecture:
- PaddleOCR scans the player row once and returns ALL text with bounding boxes
- We then map each detection to the nearest column centre
- No manual brightness-zone detection, no channel inversion logic
- Falls back gracefully if a detection is missing

Usage (drop-in replacement):
    from field_extractor_paddle import extract_fields, init_ocr

    # Call once at server startup:
    ocr = init_ocr()

    # Then per request (same signature as before):
    raw = extract_fields(img, screen_type, columns, blue_row, ocr=ocr)
"""

import re
from collections import Counter, defaultdict

import cv2
import numpy as np


# ── Model singleton ────────────────────────────────────────────────────────

_OCR_INSTANCE = None


def init_ocr():
    """
    Load PaddleOCR once. Call this at Flask app startup, not per request.
    Returns the ocr instance to pass into extract_fields().
    """
    global _OCR_INSTANCE
    if _OCR_INSTANCE is None:
        from paddleocr import PaddleOCR
        # Game screenshots are flat and horizontal — skip the doc-scan
        # preprocessing (orientation classify, unwarping, textline rotation)
        # PaddleOCR otherwise loads by default, for faster init + inference.
        _OCR_INSTANCE = PaddleOCR(
            lang='en',
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            # MKL-DNN is enabled by default on x86 CPUs and triggers a PaddleX/Paddle
            # PIR-executor bug for the PP-OCRv6 det model ("ConvertPirAttribute2Run
            # timeAttribute not support ArrayAttribute<DoubleAttribute>"). MKL-DNN
            # isn't available on Apple Silicon, which is why this only breaks deployed
            # (x86_64) containers, not local (arm64) runs.
            enable_mkldnn=False,
        )
    return _OCR_INSTANCE


# ── Core OCR helpers ───────────────────────────────────────────────────────

def _paddle_scan_row(img: np.ndarray, y_top: int, y_bot: int,
                     ocr) -> list[dict]:
    """
    Run PaddleOCR on the player row and return a list of detections:
        [{'text': str, 'conf': float, 'cx': float, 'cy': float}, ...]
    sorted left-to-right by cx.
    """
    row_crop = img[y_top:y_bot, :]
    results = ocr.predict(row_crop)
    detections = []
    for res in results:
        texts  = res.get('rec_texts',  [])
        scores = res.get('rec_scores', [])
        polys  = res.get('rec_polys',  [])
        for text, score, bbox in zip(texts, scores, polys):
            if score < 0.35:
                continue
            xs = [p[0] for p in bbox]
            ys = [p[1] for p in bbox]
            detections.append({
                'text': text.strip(),
                'conf': score,
                'cx':   sum(xs) / len(xs),
                'cy':   sum(ys) / len(ys),
            })
    detections.sort(key=lambda d: d['cx'])
    return detections


def _assign_to_columns(detections: list[dict],
                        columns: dict[str, int]) -> dict[str, str]:
    """
    For each detection, find the nearest column centre and assign it.

    Each detailed-screen stat column has TWO lines of text stacked in the
    row crop: the real value on top (e.g. "2") and a progress-bar percentage
    underneath it (e.g. "25%"). Both can land close enough in x to the same
    column centre to compete for it. Picking "whichever has higher OCR
    confidence" (the old rule) is unreliable — the percentage text is often
    read with equal or even slightly higher confidence than the real value
    (e.g. "25%" at 0.95 vs "2" at 0.94), which silently replaces the real
    stat with its percentage-bar text.

    Fix, in order:
      1. Never let a '%'-bearing detection win a column at all — none of
         these columns (dmg, actual_damage, knockdown, heal, help_up,
         revival) ever legitimately contains a '%'; that always belongs to
         the secondary bar line beneath the value.
      2. If there's still a genuine tie, prefer the topmost detection
         (smallest cy) rather than the highest-confidence one, since the
         value line is always above the percentage line in this layout —
         a much more reliable signal here than OCR confidence.
    """
    assigned: dict[str, dict] = {}
    for det in detections:
        text = det['text']
        if not text or '%' in text:
            continue
        nearest = min(columns, key=lambda f: abs(columns[f] - det['cx']))
        dist = abs(columns[nearest] - det['cx'])
        # Only accept if within half the gap to the next column
        half_gap = _half_gap(nearest, columns)
        if dist > half_gap:
            continue
        if nearest not in assigned or det['cy'] < assigned[nearest]['cy']:
            assigned[nearest] = det
    return {f: d['text'] for f, d in assigned.items()}


def _half_gap(field: str, columns: dict[str, int]) -> float:
    """Return half the distance to the nearest neighbouring column."""
    cx = columns[field]
    others = [x for f, x in columns.items() if f != field]
    if not others:
        return 200
    nearest_other = min(others, key=lambda x: abs(x - cx))
    return abs(nearest_other - cx) / 2


# ── Value parsers ───────────────────────────────────────────────────────────

def _clean_int(raw: str, max_digits: int = 5) -> str:
    """Strip non-digits, return first run of digits up to max_digits long."""
    digits = re.sub(r'[^0-9]', '', raw)
    return digits[:max_digits] if digits else ''


def _clean_kda(raw: str) -> str:
    """Extract K/D/A pattern from OCR text."""
    fixes = {'O': '0', 'o': '0', 'S': '5', 'Z': '2',
             'I': '1', 'l': '1', '|': '1', 'i': '1'}
    fixed = ''.join(fixes.get(c, c) for c in raw)
    m = re.search(r'(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{1,2})', fixed)
    return f"{m.group(1)}/{m.group(2)}/{m.group(3)}" if m else ''


def _clean_headshot(raw: str) -> str:
    """Extract decimal percentage like '66.67'."""
    hits = re.findall(r'\d+\.\d{2}', raw)
    valid = [h for h in hits if float(h) <= 100.0]
    return valid[-1] if valid else ''  # rightmost = headshot column


def _clean_survival_time(raw: str) -> str:
    """Keep the raw string — existing parser handles OCR artifacts."""
    return raw


# ── Team rank (still uses Tesseract — full image, not row crop) ────────────

def extract_team_rank(img: np.ndarray, ocr=None) -> str:
    """
    Extract #N/M team rank from the top portion of the image.
    Uses the already-loaded PaddleOCR instance (fast, no per-call overhead).
    Falls back to a single Tesseract pass only if Paddle finds nothing.
    """
    h, w = img.shape[:2]
    crop = img[int(h * 0.04): int(h * 0.30),
               int(w * 0.20): int(w * 0.80)]

    # ── Step 1: try PaddleOCR (already warmed up, ~1 call) ────────────────
    if ocr is None:
        ocr = init_ocr()

    results = ocr.predict(crop)
    for res in results:
        for text in res.get('rec_texts', []):
            m = re.search(r'#\s*(\d{1,2})\s*/\s*\d', text)
            if m:
                return m.group(1)

    # ── Step 2: single Tesseract fallback (1 call, not 56) ────────────────
    try:
        import pytesseract
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        up = cv2.resize(gray, (gray.shape[1] * 2, gray.shape[0] * 2),
                        interpolation=cv2.INTER_CUBIC)
        _, thresh = cv2.threshold(up, 60, 255, cv2.THRESH_BINARY)
        raw = pytesseract.image_to_string(thresh, config='--psm 11').strip()
        m = re.search(r'#\s*(\d{1,2})\s*/\s*\d', raw)
        if m:
            return m.group(1)
    except Exception:
        pass

    return ''

# def extract_team_rank(img: np.ndarray) -> str:
#     """
#     Extract #N/M team rank from the top portion of the image.
#     Uses Tesseract because PaddleOCR struggles with large stylized text
#     mixed with background artwork.
#     """
#     try:
#         import pytesseract
#         h, w = img.shape[:2]
#         crop = img[int(h * 0.04): int(h * 0.30),
#                    int(w * 0.20): int(w * 0.80)]
#         gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
#         votes = []
#         for scale in (2, 3):
#             for t in (30, 40, 50, 60, 80, 100, 120):
#                 up = cv2.resize(gray,
#                                 (gray.shape[1] * scale, gray.shape[0] * scale),
#                                 interpolation=cv2.INTER_CUBIC)
#                 _, thresh = cv2.threshold(up, t, 255, cv2.THRESH_BINARY)
#                 for psm in (11, 12, 6, 7):
#                     raw = pytesseract.image_to_string(
#                         thresh, config=f'--psm {psm}'
#                     ).strip()
#                     m = re.search(r'#\s*(\d{1,2})\s*/\s*\d', raw)
#                     if m:
#                         votes.append(m.group(1))
#         return Counter(votes).most_common(1)[0][0] if votes else ''
#     except Exception:
#         return ''


# ── Main entry point ────────────────────────────────────────────────────────

def extract_fields(img: np.ndarray, screen_type: str,
                   columns: dict, blue_row: dict,
                   ocr=None) -> dict:
    """
    Drop-in replacement for the Tesseract-based extract_fields().

    Extra parameter:
        ocr : PaddleOCR instance from init_ocr(). If None, initialises
              one automatically (slower — prefer passing it from app startup).
    """
    if ocr is None:
        ocr = init_ocr()

    h, w = img.shape[:2]
    y_top = blue_row['y_top']
    y_bot = blue_row['y_bottom']

    # Scan the player row once with PaddleOCR
    detections = _paddle_scan_row(img, y_top, y_bot, ocr)

    # Map detections to columns
    raw_by_col = _assign_to_columns(detections, columns)

    # result = {'team_rank': extract_team_rank(img)}
    result = {'team_rank': extract_team_rank(img, ocr=ocr)}

    if screen_type == 'detailed':
        # KDA: leftmost detection before DMG column
        dmg_x = columns.get('dmg', int(w * 0.36))
        kda_candidates = [d for d in detections if d['cx'] < dmg_x]
        kda_raw = ' '.join(d['text'] for d in kda_candidates)
        result['kda'] = _clean_kda(kda_raw)

        for field in ['dmg', 'actual_damage', 'knockdown',
                      'heal', 'help_up', 'revival']:
            raw = raw_by_col.get(field, '')
            max_d = 5 if field == 'dmg' else 4
            result[field] = _clean_int(raw, max_d)

        # Headshot: rightmost column — take any detection to the right of revival
        revival_x = columns.get('revival', int(w * 0.77))
        hs_candidates = [d for d in detections if d['cx'] > revival_x]
        hs_raw = ' '.join(d['text'] for d in hs_candidates)
        result['headshot_rate'] = _clean_headshot(hs_raw)

    elif screen_type == 'summary':
        for field in ['kills', 'assists', 'dmg', 'revival']:
            raw = raw_by_col.get(field, '')
            result[field] = _clean_int(raw, 5)

        # Survival time: rightmost column
        st_x = columns.get('survival_time', int(w * 0.60))
        st_candidates = [d for d in detections if d['cx'] > st_x - 50]
        st_raw = st_candidates[0]['text'] if st_candidates else ''
        result['survival_time'] = _clean_survival_time(st_raw)

    return result
