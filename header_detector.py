"""
Step 2 — Header Detector
Identifies the screen type from the column header row and returns
a map of field_name -> x_center (pixel) for every column.

Screen A (summary):   NAME | K | A | DMG | REVIVAL | SURVIVAL TIME
Screen B (detailed):  K/D/A | DMG | ACTUAL DAMAGE | KNOCKDOWN | HEAL | HELP UP | REVIVAL | HEADSHOT RATE

Missing columns (e.g. HELP UP which OCR rarely catches) are filled in
by linear interpolation from the detected neighbours.
"""

import cv2
import numpy as np
import pytesseract

# ── OCR keyword → internal field name ────────────────────────────────────────

_DETAILED_KEYWORDS: dict[str, str | None] = {
    "K/D/A":      "kda",
    "KDA":        "kda",
    "DMG":        "dmg",
    "OMG":        "dmg",           # common OCR misread of DMG
    "ACTUAL":     "actual_damage",
    "DAMAGE":     None,            # second word of "ACTUAL DAMAGE" — skip
    "KNOCKDOWN":  "knockdown",
    "HEAL":       "heal",
    "HELP":       "help_up",
    "HELPUP":     "help_up",
    "REVIVAL":    "revival",
    "HEADSHOT":   "headshot_rate",
    "RATE":       None,            # second word of "HEADSHOT RATE" — skip
}

_SUMMARY_KEYWORDS: dict[str, str | None] = {
    "K":            "kills",
    "A":            "assists",
    "DMG":          "dmg",
    "OMG":          "dmg",
    "REVIVAL":      "revival",
    "SURVIVAL":     "survival_time",
    "SURVIVALTIME": "survival_time",
    "NAME":         None,          # not a stat column we extract
    "RATING":       None,          # BR-Ranked has a RATING column — ignore
}

# ── Relative column positions (0 = leftmost stat column, 1 = rightmost) ─────
# Used to interpolate any column that OCR misses.

_DETAILED_REL: dict[str, float] = {
    "kda":           0.000,
    "dmg":           0.115,
    "actual_damage": 0.267,
    "knockdown":     0.413,
    "heal":          0.550,
    "help_up":       0.720,   # frequently missed by OCR
    "revival":       0.850,
    "headshot_rate": 1.000,
}

_SUMMARY_REL: dict[str, float] = {
    "kills":         0.000,
    "assists":       0.200,
    "dmg":           0.480,
    "revival":       0.720,
    "survival_time": 1.000,
}


# ── Public API ────────────────────────────────────────────────────────────────

def get_column_map(img: np.ndarray) -> tuple[str, dict[str, int]]:
    """
    Detect the screen type and build a column X-position map.

    Args:
        img: BGR image (numpy array from cv2.imread)

    Returns:
        (screen_type, columns) where:
            screen_type : "detailed" | "summary" | "unknown"
            columns     : dict mapping field_name -> x_center in original image pixels

        Detailed fields : kda, dmg, actual_damage, knockdown, heal,
                          help_up, revival, headshot_rate
        Summary fields  : kills, assists, dmg, revival, survival_time
    """
    h, w = img.shape[:2]

    # Crop the header zone (slightly wide to catch 2-line headers)
    y1 = int(h * 0.26)
    y2 = int(h * 0.50)
    header_zone = img[y1:y2, :]
    zone_h = y2 - y1

    # Preprocess: grayscale → upscale 2× → binary threshold
    gray = cv2.cvtColor(header_zone, cv2.COLOR_BGR2GRAY)
    scale = 2
    upscaled = cv2.resize(
        gray, (w * scale, zone_h * scale), interpolation=cv2.INTER_CUBIC
    )
    _, thresh = cv2.threshold(upscaled, 140, 255, cv2.THRESH_BINARY)

    # OCR with bounding boxes
    config = "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ/. "
    data = pytesseract.image_to_data(
        thresh, config=config, output_type=pytesseract.Output.DICT
    )

    # Collect (word, x_center_original) pairs
    word_positions: list[tuple[str, int]] = []
    for i, raw_word in enumerate(data["text"]):
        word = raw_word.strip().upper().replace(" ", "")
        if not word or data["conf"][i] < 10:
            continue
        x_scaled = data["left"][i] + data["width"][i] // 2
        x_orig = x_scaled // scale
        word_positions.append((word, x_orig))

    # Determine screen type
    all_words = {w for w, _ in word_positions}
    is_detailed = bool(
        all_words & {"K/D/A", "KDA", "KNOCKDOWN", "ACTUAL", "HEADSHOT"}
    )
    is_summary = bool(all_words & {"SURVIVAL", "SURVIVALTIME"}) or (
        "K" in all_words
        and "A" in all_words
        and "K/D/A" not in all_words
        and "KDA" not in all_words
    )

    if is_detailed:
        screen_type = "detailed"
        keyword_map = _DETAILED_KEYWORDS
        rel_map = _DETAILED_REL
    elif is_summary:
        screen_type = "summary"
        keyword_map = _SUMMARY_KEYWORDS
        rel_map = _SUMMARY_REL
    else:
        return "unknown", {}

    # Map detected words to field names (keep first / leftmost occurrence)
    columns: dict[str, int] = {}
    for word, x in word_positions:
        field = keyword_map.get(word)
        if field and field not in columns:
            columns[field] = x

    # Fill missing columns via linear interpolation
    columns = _interpolate_missing(columns, rel_map)

    return screen_type, columns


# ── Helpers ───────────────────────────────────────────────────────────────────

def _interpolate_missing(
    columns: dict[str, int], rel_map: dict[str, float]
) -> dict[str, int]:
    """
    Fill in any field missing from `columns` by interpolating between
    the detected anchors using the relative position map.
    Requires at least 2 detected columns; otherwise returns as-is.
    """
    detected = {k: v for k, v in columns.items() if k in rel_map}
    if len(detected) < 2:
        return columns

    # Sort detected anchors by relative position
    anchors = sorted((rel_map[k], v) for k, v in detected.items())
    rel_min, x_min = anchors[0]
    rel_max, x_max = anchors[-1]

    if rel_max == rel_min:
        return columns

    pixel_span = x_max - x_min
    rel_span = rel_max - rel_min

    filled = dict(columns)
    for field, rel in rel_map.items():
        if field not in filled:
            x_interp = int(x_min + (rel - rel_min) / rel_span * pixel_span)
            filled[field] = x_interp

    return filled


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_cases = [
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184819.png", "detailed"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184834.png", "summary"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184845.png", "detailed"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184905.png", "summary"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184914.png", "detailed"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184938.png", "summary"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_184949.png", "detailed"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_185002.png", "summary"),
        ("/mnt/user-data/uploads/Screenshot_2026-06-10_185012.png", "detailed"),
        ("/mnt/user-data/uploads/s2-1.jpeg",                        "detailed"),
        ("/mnt/user-data/uploads/s2-2.jpeg",                        "summary"),
    ]

    passed = 0
    for path, expected_type in test_cases:
        img = cv2.imread(path)
        if img is None:
            print(f"SKIP  {path.split('/')[-1]} (not found)")
            continue
        h, w = img.shape[:2]
        screen_type, columns = get_column_map(img)
        ok = screen_type == expected_type
        passed += ok
        status = "PASS" if ok else "FAIL"
        print(f"{status}  {path.split('/')[-1]:45s}  [{screen_type}]")
        for field, x in sorted(columns.items(), key=lambda kv: kv[1]):
            print(f"       {field:20s}  x={x:4d}  ({x / w:.2f})")
        print()

    print(f"{passed}/{len(test_cases)} passed")
