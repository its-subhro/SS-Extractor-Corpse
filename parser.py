"""
Step 4 — Parser
Converts raw OCR strings from field_extractor into typed values
matching the final JSON schema.

Output schema:
{
    kills, deaths, assists,          # int — from KDA
    damage, actualDamage,            # int
    knockdown, heal, helpUp,         # int
    revival,                         # int
    survivalTime,                    # int — minutes only
    headShotRate,                    # float — numeric, no %
    teamRank,                        # int
    playerRankInTeam                 # int 1-4
}
"""

import re


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_int(raw: str, default: int = 0) -> int:
    """
    Extract the first contiguous integer sequence from a raw OCR string.

    Uses re.search instead of stripping all non-digits, so that a noisy
    result like '7 3' (where '7' is column-bleed and '3' is the real value)
    returns 7 (the first digit run) rather than 73 (all digits concatenated).
    The caller (merge logic / cross-screen validation) can catch obvious
    mismatches; the crop-boundary fixes in field_extractor prevent most bleed.
    """
    if not raw:
        return default
    m = re.search(r"\d+", raw)
    return int(m.group(0)) if m else default


def _parse_kda(raw: str) -> tuple[int, int, int]:
    """
    Parse 'K/D/A' string → (kills, deaths, assists).
    Handles partial results (e.g. '2/0' missing kills → kills=0).
    """
    if not raw:
        return 0, 0, 0

    # Normalise: keep only digits and slashes
    cleaned = re.sub(r"[^0-9/]", "", raw)
    parts = [p for p in cleaned.split("/") if p != ""]

    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2])
    elif len(parts) == 2:
        # Missing first digit (thin-font '1' not detected)
        # deaths=parts[0], assists=parts[1]; kills unknown → default 0
        return 0, int(parts[0]), int(parts[1])
    elif len(parts) == 1:
        return 0, int(parts[0]), 0
    return 0, 0, 0


def _parse_survival_time(raw: str) -> int:
    """
    Parse "MM'SS\"" (or OCR variants) → minutes (int, truncated).

    Known Tesseract quirks on Free Fire screenshots:
    - Two adjacent thin '1' digits are read as 'T' → "T'32\"" means "11'32\""
    - The apostrophe is sometimes dropped → "132\"" or "1132"
    - 3-digit result "132" means M'SS where leading minute digit was cut
    """
    if not raw:
        return 0

    # Normalise: replace T/TI at the start (before apostrophe) with "11"
    # e.g. "T'32\"" → "11'32\""  |  "TI'32" → "11'32"
    normalised = re.sub(r"^[TI]{1,2}(?=['\u2019])", "11", raw.strip())

    # Standard MM'SS pattern
    m = re.search(r"(\d+)['\u2019](\d+)", normalised)
    if m:
        return int(m.group(1))

    # 4-digit fallback: OCR dropped the apostrophe → "1132" = 11min 32s
    digits_only = re.sub(r"[^0-9]", "", raw)
    if len(digits_only) == 4:
        mins = int(digits_only[:2])
        secs = int(digits_only[2:])
        if 0 <= mins <= 30 and 0 <= secs <= 59:
            return mins

    # 3-digit fallback: leading minute digit was cut → "132" = 1min 32s
    if len(digits_only) == 3:
        mins = int(digits_only[0])
        secs = int(digits_only[1:])
        if 0 <= mins <= 30 and 0 <= secs <= 59:
            return mins

    # Last resort: first number
    m2 = re.search(r"\d+", raw)
    return int(m2.group(0)) if m2 else 0


def _parse_headshot_rate(raw: str) -> float:
    """Parse '100.00' or '0.00%' or similar → float (e.g. 100.0)."""
    if not raw:
        return 0.0
    m = re.search(r"\d+\.\d+", raw)
    if m:
        return float(m.group(0))
    digits = re.sub(r"[^0-9]", "", raw)
    return float(digits) if digits else 0.0


# ── Public API ────────────────────────────────────────────────────────────────

def parse_detailed(raw: dict) -> dict:
    """
    Parse raw OCR dict from a detailed (Screen B) image.
    Returns partial schema dict (no survivalTime — not on this screen).
    """
    kills, deaths, assists = _parse_kda(raw.get("kda", ""))
    return {
        "kills":         kills,
        "deaths":        deaths,
        "assists":       assists,
        "damage":        _to_int(raw.get("dmg", "")),
        "actualDamage":  _to_int(raw.get("actual_damage", "")),
        "knockdown":     _to_int(raw.get("knockdown", "")),
        "heal":          _to_int(raw.get("heal", "")),
        "helpUp":        _to_int(raw.get("help_up", "")),
        "revival":       _to_int(raw.get("revival", "")),
        "headShotRate":  _parse_headshot_rate(raw.get("headshot_rate", "")),
        "teamRank":      _to_int(raw.get("team_rank", "")),
    }


def parse_summary(raw: dict) -> dict:
    """
    Parse raw OCR dict from a summary (Screen A) image.
    Returns partial schema dict (no detailed stats — not on this screen).
    """
    return {
        "kills":        _to_int(raw.get("kills", "")),
        "assists":      _to_int(raw.get("assists", "")),
        "damage":       _to_int(raw.get("dmg", "")),
        "revival":      _to_int(raw.get("revival", "")),
        "survivalTime": _parse_survival_time(raw.get("survival_time", "")),
        "teamRank":     _to_int(raw.get("team_rank", "")),
    }


def merge(detailed: dict, summary: dict, player_rank: int) -> dict:
    """
    Merge detailed + summary parsed dicts into the final JSON schema.
    Detailed screen is the authority for overlapping fields (kills, assists,
    damage, revival) except survivalTime which only comes from summary.
    playerRankInTeam comes from blue-row geometry (Step 1).
    """
    return {
        "kills":            detailed.get("kills", summary.get("kills", 0)),
        "deaths":           detailed.get("deaths", 0),
        # "assists":          detailed.get("assists", summary.get("assists", 0)),
        "assists":          detailed.get("assists") or summary.get("assists", 0),
        "damage":           detailed.get("damage", summary.get("damage", 0)),
        "actualDamage":     detailed.get("actualDamage", 0),
        "knockdown":        detailed.get("knockdown", 0),
        "heal":             detailed.get("heal", 0),
        "helpUp":           detailed.get("helpUp", 0),
        "revival":          detailed.get("revival", summary.get("revival", 0)),
        "survivalTime":     summary.get("survivalTime", 0),
        "headShotRate":     detailed.get("headShotRate", 0.0),
        "teamRank":         detailed.get("teamRank") or summary.get("teamRank", 0),
        "playerRankInTeam": player_rank,
    }