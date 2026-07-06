"""
Step 1 — Blue Row Detector  (v2 — dual-strategy for dark phone themes)

Strategy A (bright theme, PC):
  Original HSV range for the bright teal-blue highlight (V >= 80).

Strategy B (dark theme, phone):
  The highlight on dark-themed screenshots is a very dark teal (H≈130-145,
  S≈100-200, V=8-40). Instead of color-matching it alone (too close to
  background), we:
    1. Scan a wide horizontal strip in the stat-column zone.
    2. For each row compute the mean hue in that strip.
    3. Look for a row whose hue is significantly MORE teal (H≈130-145)
       than its immediate neighbours — that's the highlighted row.

Strategy C (fallback — max-coverage of either band):
  Pick the band with the highest total blue-range pixel count, accepting
  V as low as 8.
"""

import cv2
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks


# ── HSV constants ─────────────────────────────────────────────────────────────

# Bright highlight (PC / light theme)
BLUE_HSV_LOWER_BRIGHT = np.array([95,  150,  80])
BLUE_HSV_UPPER_BRIGHT = np.array([115, 255, 210])

# Dark highlight (phone / dark theme) — same hue family, very low value
BLUE_HSV_LOWER_DARK = np.array([95,  80,  5])
BLUE_HSV_UPPER_DARK = np.array([150, 255, 50])

BLUE_ROW_MIN_COVERAGE = 0.20
AVATAR_SKIP_FRACTION  = 0.28


def _group_consecutive(rows: np.ndarray, gap: int = 8) -> list[tuple[int, int]]:
    if len(rows) == 0:
        return []
    bands = []
    start = int(rows[0])
    prev  = int(rows[0])
    for r in rows[1:]:
        r = int(r)
        if r - prev > gap:
            bands.append((start, prev))
            start = r
        prev = r
    bands.append((start, prev))
    return bands


def find_blue_row(img: np.ndarray) -> dict:
    h, w = img.shape[:2]
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    usable_width = w * (1.0 - AVATAR_SKIP_FRACTION)
    threshold    = usable_width * BLUE_ROW_MIN_COVERAGE

    # ── Try Strategy A: bright highlight ─────────────────────────────────────
    result = _try_hsv_range(img, hsv, h, w,
                            BLUE_HSV_LOWER_BRIGHT, BLUE_HSV_UPPER_BRIGHT,
                            threshold, min_band_height=20)
    if result is not None:
        return result

    # ── Try Strategy B: dark highlight — hue contrast detection ──────────────
    result = _dark_theme_detection(img, hsv, h, w)
    if result is not None:
        return result

    # ── Try Strategy C: broad dark range ────────────────────────────────────
    result = _try_hsv_range(img, hsv, h, w,
                            BLUE_HSV_LOWER_DARK, BLUE_HSV_UPPER_DARK,
                            threshold * 0.5, min_band_height=30)
    if result is not None:
        return result

    raise ValueError("No blue highlighted row found in image.")


def _try_hsv_range(img, hsv, h, w, lower, upper, threshold,
                   min_band_height=20) -> dict | None:
    mask = cv2.inRange(hsv, lower, upper)
    mask[:, :int(w * AVATAR_SKIP_FRACTION)] = 0
    counts = np.sum(mask > 0, axis=1)
    candidates = np.where(counts > threshold)[0]
    if len(candidates) == 0:
        return None
    bands = _group_consecutive(candidates, gap=8)
    # Filter out bands that are too short (likely just a bar, not a full row)
    bands = [(s, e) for s, e in bands if (e - s) >= min_band_height]
    if not bands:
        return None
    best = max(bands, key=lambda b: counts[b[0]:b[1]+1].sum())
    y_top, y_bot = best
    return _build_result(img, h, w, y_top, y_bot)


def _dark_theme_detection(img, hsv, h, w) -> dict | None:
    """
    Detect the blue highlight in dark-theme phone screenshots.

    The highlight adds a subtle teal tint to an otherwise near-black row.
    We scan mean hue in the stat-column zone row-by-row, then find the
    continuous band whose mean hue is most distinctly in the blue-teal
    range (H≈95–150 in OpenCV) compared to neighbours.
    """
    # Only look in the table area
    y_start = int(h * 0.25)
    y_end   = int(h * 0.90)
    x_start = int(w * AVATAR_SKIP_FRACTION)
    x_end   = int(w * 0.95)

    zone_hsv = hsv[y_start:y_end, x_start:x_end]

    # Create a mask for blue-teal hue (H=95-150, any saturation/value)
    # but require some minimum saturation so pure-grey rows don't match
    teal_mask = cv2.inRange(
        zone_hsv,
        np.array([95, 60, 0]),
        np.array([150, 255, 255])
    )

    # Per-row teal pixel count
    teal_counts = np.sum(teal_mask > 0, axis=1).astype(float)

    # Smooth to merge adjacent rows
    smoothed = uniform_filter1d(teal_counts, size=5)

    # Normalise by zone width so it's a coverage fraction
    zone_width = x_end - x_start
    coverage = smoothed / zone_width

    # Find rows that have >= 30% teal coverage (much more than dark background)
    threshold = 0.30
    above = np.where(coverage >= threshold)[0]
    if len(above) == 0:
        return None

    bands = _group_consecutive(above, gap=8)
    # Need a reasonably tall band to be a full row (not a thin line/bar)
    bands = [(s, e) for s, e in bands if (e - s) >= 25]
    if not bands:
        return None

    # Pick the band with highest mean coverage
    best = max(bands, key=lambda b: coverage[b[0]:b[1]+1].mean())
    y_top = y_start + best[0]
    y_bot = y_start + best[1]

    return _build_result(img, h, w, y_top, y_bot)


def _build_result(img, h, w, y_top, y_bot) -> dict:
    y_center  = (y_top + y_bot) // 2
    blue_height = y_bot - y_top
    rank, row_height = _count_rows_above(img, h, w, y_top, blue_height)
    return {
        "y_top":              y_top,
        "y_bottom":           y_bot,
        "y_center":           y_center,
        "row_height":         row_height,
        "player_rank_in_team": rank,
    }


def _count_rows_above(img, h, w, blue_y_top, blue_height) -> tuple[int, int]:
    x1 = int(w * 0.35)
    x2 = int(w * 0.90)
    y_search_top = int(h * 0.28)
    y_search_bot = blue_y_top

    if y_search_bot - y_search_top < 40:
        return 1, blue_height

    zone     = img[y_search_top:y_search_bot, x1:x2]
    gray     = cv2.cvtColor(zone, cv2.COLOR_BGR2GRAY).astype(float)
    smoothed = uniform_filter1d(gray.mean(axis=1), size=6)

    peaks, props = find_peaks(smoothed, distance=50, prominence=4)
    if len(peaks) == 0:
        return 1, blue_height

    max_prom  = props["prominences"].max()
    min_thr   = max(6.0, max_prom * 0.15)
    keep      = props["prominences"] >= min_thr
    sig_peaks = peaks[keep]

    rank = max(1, int(len(sig_peaks)))

    row_height = blue_height
    if len(sig_peaks) >= 2:
        spacings = [sig_peaks[i+1] - sig_peaks[i]
                    for i in range(len(sig_peaks) - 1)]
        valid = [s for s in spacings if s >= 50]
        if valid:
            row_height = int(np.median(valid))

    return rank, row_height