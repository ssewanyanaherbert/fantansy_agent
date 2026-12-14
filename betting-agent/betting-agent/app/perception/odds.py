"""Odds text -> decimal odds. Deterministic on purpose: the vision model copies
odds exactly as printed and this code does the maths, so a model can never
'round' 11/10 into 2.2."""
from __future__ import annotations

import re


def to_decimal(text: str | None) -> float | None:
    if text is None:
        return None
    t = str(text).strip().lower().replace(",", ".")
    if not t:
        return None
    if t in ("evs", "evens", "even", "ev"):
        return 2.0
    m = re.fullmatch(r"(\d+)\s*/\s*(\d+)", t)                       # fractional 11/10
    if m and int(m.group(2)) > 0:
        return round(1 + int(m.group(1)) / int(m.group(2)), 4)
    m = re.fullmatch(r"([+-])\s*(\d{3,5})", t)                      # American +110 / -150
    if m:
        v = int(m.group(2))
        return round(1 + v / 100, 4) if m.group(1) == "+" else round(1 + 100 / v, 4)
    m = re.fullmatch(r"@?\s*(\d+(?:\.\d+)?)", t)                    # decimal 2.10
    if m:
        v = float(m.group(1))
        return v if v > 1.0 else None
    return None
