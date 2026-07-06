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

── Design note: None means "could not confidently read this field" ──────────
Every _parse_* helper below returns None (not 0) when a field could not be
read, instead of silently guessing 0. This matters because 0 is a common,
completely valid stat value (0 assists, 0 revives, 0 knockdowns, etc.), so
using 0 as a "missing" sentinel made it indistinguishable from a real zero
and broke cross-screen fallback in merge() — a failed OCR read on the
detailed screen would masquerade as a confirmed zero and block fallback to
the summary screen, which often reads the same stat more reliably.
"""

import re
from typing import Optional


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_int(raw: str) -> Optional[int]:
    """
    Extract the first contiguous integer sequence from a raw OCR string.
    Returns None if nothing could be read (caller decides the final default).

    Uses re.search instead of stripping all non-digits, so that a noisy
    result like '7 3' (where '7' is column-bleed and '3' is the real value)
    returns 7 (the first digit run) rather than 73 (all digits concatenated).
    """
    if not raw:
        return None
    m = re.search(r"\d+", raw)
    return int(m.group(0)) if m else None


def _parse_kda(raw: str) -> tuple[Optional[int], Optional[int], Optional[int]]:
    """
    Parse 'K/D/A' string → (kills, deaths, assists), each Optional[int].

    Only the full 3-part case ('K/D/A') can be assigned with confidence.
    If OCR only recovers 1 or 2 of the 3 numbers, there is no reliable way
    to tell *which* digit(s) were dropped — assuming it's always the first
    ("kills") digit, as earlier code did, silently mis-assigns values
    whenever a different digit was actually the one missed (e.g. the
    middle 'deaths' digit). Rather than guess, we return None for every
    field in that case:
      - kills / assists can still be recovered from the summary screen
        in merge() (both appear there too).
      - deaths has no other source and will fall back to 0 in merge(),
        same as it would have under the old guess — but now it's an
        honest "unknown" instead of a confidently-wrong assignment.
    """
    if not raw:
        return None, None, None

    # Normalise: keep only digits and slashes
    cleaned = re.sub(r"[^0-9/]", "", raw)
    parts = [p for p in cleaned.split("/") if p != ""]

    if len(parts) == 3:
        return int(parts[0]), int(parts[1]), int(parts[2])

    # 1 or 2 parts recovered: ambiguous which digit(s) were dropped — don't guess.
    return None, None, None


def _parse_survival_time(raw: str) -> Optional[int]:
    """
    Parse "MM'SS\"" (or OCR variants) → minutes (int, truncated).
    Returns None if nothing usable could be read.

    Known Tesseract quirks on Free Fire screenshots:
    - Two adjacent thin '1' digits are read as 'T' → "T'32\"" means "11'32\""
    - The apostrophe is sometimes dropped → "132\"" or "1132"
    - 3-digit result "132" means M'SS where leading minute digit was cut

    NOTE — known unresolved ambiguity: a 3-digit result like "713" is
    inherently ambiguous between "7'13"" (a perfectly normal single-digit
    minute value) and "17'13"" with a dropped leading '1'. There is no
    second on-screen source for survival time to cross-check against, so
    this can't be fully disambiguated here. We keep the existing
    single-digit-minute assumption since it's the more common case, but
    this remains a known source of undercounting for 10-19 minute
    survival times if a leading digit is dropped by OCR.
    """
    if not raw:
        return None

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
    # (see ambiguity note in the docstring above)
    if len(digits_only) == 3:
        mins = int(digits_only[0])
        secs = int(digits_only[1:])
        if 0 <= mins <= 30 and 0 <= secs <= 59:
            return mins

    # Last resort: first number
    m2 = re.search(r"\d+", raw)
    return int(m2.group(0)) if m2 else None


def _parse_headshot_rate(raw: str) -> Optional[float]:
    """Parse '100.00' or '0.00%' or similar → float (e.g. 100.0). None if unreadable."""
    if not raw:
        return None
    m = re.search(r"\d+\.\d+", raw)
    if m:
        return float(m.group(0))
    digits = re.sub(r"[^0-9]", "", raw)
    return float(digits) if digits else None


def _first_not_none(*values, default=0):
    """Return the first value that is not None, else `default`."""
    for v in values:
        if v is not None:
            return v
    return default


# ── Public API ────────────────────────────────────────────────────────────────

def parse_detailed(raw: dict) -> dict:
    """
    Parse raw OCR dict from a detailed (Screen B) image.
    Returns partial schema dict (no survivalTime — not on this screen).
    Fields may be None where OCR could not confidently read them; merge()
    resolves those against the summary screen where possible.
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
    Fields may be None where OCR could not confidently read them.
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
    Detailed screen is the preferred source for overlapping fields (kills,
    assists, damage, revival, teamRank), falling back to the summary screen
    only when the detailed screen genuinely failed to read that field
    (value is None) — not merely when it read a real 0.
    survivalTime only comes from summary; playerRankInTeam comes from
    blue-row geometry (Step 1).
    """
    return {
        "kills":            _first_not_none(detailed.get("kills"), summary.get("kills")),
        "deaths":           _first_not_none(detailed.get("deaths")),
        "assists":          _first_not_none(detailed.get("assists"), summary.get("assists")),
        "damage":           _first_not_none(detailed.get("damage"), summary.get("damage")),
        "actualDamage":     _first_not_none(detailed.get("actualDamage")),
        "knockdown":        _first_not_none(detailed.get("knockdown")),
        "heal":             _first_not_none(detailed.get("heal")),
        "helpUp":           _first_not_none(detailed.get("helpUp")),
        "revival":          _first_not_none(detailed.get("revival"), summary.get("revival")),
        "survivalTime":     _first_not_none(summary.get("survivalTime")),
        "headShotRate":     _first_not_none(detailed.get("headShotRate"), default=0),
        "teamRank":         _first_not_none(detailed.get("teamRank"), summary.get("teamRank")),
        "playerRankInTeam": player_rank,
    }