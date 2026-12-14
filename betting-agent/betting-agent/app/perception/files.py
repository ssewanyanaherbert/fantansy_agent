"""Attachment intake: validate, sniff the real type, normalise.

  image  -> re-encoded JPEG (EXIF stripped, auto-rotated, long side <= MAX_IMAGE_SIDE)
  csv / json -> match history rows, or odds/selection rows
  txt / md / pdf -> text chunks for RAG

The declared content type is never trusted; the bytes decide.
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

MAX_FILES        = int(os.getenv("MAX_FILES", "6"))
MAX_IMAGE_BYTES  = int(os.getenv("MAX_IMAGE_BYTES", str(8 * 1024 * 1024)))
MAX_FILE_BYTES   = int(os.getenv("MAX_FILE_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_SIDE   = int(os.getenv("MAX_IMAGE_SIDE", "1568"))      # fewer vision tokens, still legible
MAX_IMAGE_PIXELS = int(os.getenv("MAX_IMAGE_PIXELS", str(40_000_000)))
CHUNK_CHARS      = int(os.getenv("RAG_CHUNK_CHARS", "900"))
MAX_ROWS         = int(os.getenv("MAX_UPLOAD_ROWS", "50000"))
# =============================================================================

import base64
import csv
import hashlib
import io
import json
from dataclasses import dataclass
from datetime import date, datetime

from app.perception.odds import to_decimal
from app.schemas import Attachment, MarketType, MatchRecord, SlipSelection
from app.sources.teams import canonical_team

IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "GIF"}


@dataclass
class Intake:
    kind: str                     # image | table | text | rejected
    filename: str
    sha256: str = ""
    image_b64: str = ""           # normalised JPEG, base64
    rows: list[dict] | None = None
    text: str = ""
    error: str = ""


def _image(raw: bytes) -> tuple[str | None, str]:
    from PIL import Image, ImageOps
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = probe.format
            probe.verify()
        if fmt not in IMAGE_FORMATS:
            return None, f"unsupported image format {fmt}"
        with Image.open(io.BytesIO(raw)) as im:
            im.seek(0)
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=90)          # re-encoding drops EXIF / GPS
        return base64.b64encode(buf.getvalue()).decode(), ""
    except Exception as e:
        return None, f"not a readable image ({type(e).__name__})"


def _is_image(raw: bytes) -> bool:
    return raw[:8].startswith(b"\x89PNG") or raw[:3] == b"\xff\xd8\xff" or raw[:4] == b"GIF8" \
        or (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")


def _pdf_text(raw: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(raw))
    return "\n".join((p.extract_text() or "") for p in reader.pages[:50])


def intake(att: Attachment) -> Intake:
    name = att.filename or "file"
    try:
        raw = base64.b64decode(att.data_b64, validate=False)
    except Exception:
        return Intake("rejected", name, error="attachment is not valid base64")
    sha = hashlib.sha256(raw).hexdigest()
    if _is_image(raw):
        if len(raw) > MAX_IMAGE_BYTES:
            return Intake("rejected", name, sha, error=f"image larger than {MAX_IMAGE_BYTES // 2**20} MB")
        b64, err = _image(raw)
        return Intake("image", name, sha, image_b64=b64) if b64 else Intake("rejected", name, sha, error=err)
    if len(raw) > MAX_FILE_BYTES:
        return Intake("rejected", name, sha, error=f"file larger than {MAX_FILE_BYTES // 2**20} MB")
    low = name.lower()
    if raw[:5] == b"%PDF-":
        try:
            return Intake("text", name, sha, text=_pdf_text(raw))
        except Exception as e:
            return Intake("rejected", name, sha, error=f"unreadable PDF ({type(e).__name__})")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = raw.decode("latin-1")
        except Exception:
            return Intake("rejected", name, sha, error="binary file type not supported")
    control = sum(1 for c in text[:4000] if ord(c) < 32 and c not in "\r\n\t")
    if "\x00" in text[:4000] or control > 0.05 * max(len(text[:4000]), 1):
        return Intake("rejected", name, sha, error="binary file type not supported (send images, CSV, JSON, TXT or PDF)")
    if low.endswith(".json") or text.lstrip()[:1] in ("[", "{"):
        try:
            data = json.loads(text)
            rows = data if isinstance(data, list) else data.get("rows") or data.get("matches") or [data]
            return Intake("table", name, sha, rows=[r for r in rows if isinstance(r, dict)][:MAX_ROWS])
        except (json.JSONDecodeError, AttributeError):
            pass
    if low.endswith((".csv", ".tsv")) or ("," in text.split("\n", 1)[0] and text.count("\n") >= 1):
        dialect = "excel-tab" if low.endswith(".tsv") else "excel"
        rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))[:MAX_ROWS]
        return Intake("table", name, sha, rows=rows, text=text)     # text kept: unrecognised tables fall back to RAG
    return Intake("text", name, sha, text=text)


# ----------------------------------------------------------------------------- tables
def _k(row: dict) -> dict:
    return {str(k).strip().lower().replace(" ", "_"): v for k, v in row.items() if k is not None}


def _date(v) -> date | None:
    if v in (None, ""):
        return None
    s = str(v).strip()[:10]
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d/%m/%y", "%d.%m.%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


MARKET_ALIASES = {
    "1x2": MarketType.result_1x2, "match result": MarketType.result_1x2, "result": MarketType.result_1x2,
    "win": MarketType.result_1x2, "ft result": MarketType.result_1x2,
    "double chance": MarketType.double_chance, "double_chance": MarketType.double_chance, "dc": MarketType.double_chance,
    "over/under": MarketType.over_under, "over_under": MarketType.over_under, "total goals": MarketType.over_under,
    "goals": MarketType.over_under, "btts": MarketType.btts, "gg/ng": MarketType.btts,
    "both teams to score": MarketType.btts, "correct score": MarketType.correct_score,
    "correct_score": MarketType.correct_score, "corners": MarketType.corners_over_under,
    "corners_over_under": MarketType.corners_over_under, "total corners": MarketType.corners_over_under,
}


def market_of(v) -> MarketType | None:
    if v is None:
        return None
    s = str(v).strip().lower()
    if s in MARKET_ALIASES:
        return MARKET_ALIASES[s]
    try:
        return MarketType(s)
    except ValueError:
        return None


def parse_table(rows: list[dict]) -> tuple[list[MatchRecord], list[SlipSelection], list[str]]:
    """Detect what a table is and convert it. Returns (records, selections, notes)."""
    if not rows:
        return [], [], ["empty table"]
    keys = set(_k(rows[0]))
    records, selections, bad = [], [], 0
    if {"hometeam", "fthg"} <= keys:                                  # football-data.co.uk format
        from app.jobs.ingest_history import parse_football_data_csv
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
        return parse_football_data_csv(buf.getvalue(), source="upload"), [], []
    if {"home", "away", "home_goals", "away_goals"} <= keys:            # generic results
        for r in map(_k, rows):
            d, hg, ag = _date(r.get("date") or r.get("match_date")), _int(r.get("home_goals")), _int(r.get("away_goals"))
            if d is None or hg is None or ag is None or not r.get("home") or not r.get("away"):
                bad += 1; continue
            records.append(MatchRecord(match_date=d, home=canonical_team(r["home"]), away=canonical_team(r["away"]),
                                       home_goals=hg, away_goals=ag, home_corners=_int(r.get("home_corners")),
                                       away_corners=_int(r.get("away_corners")), competition=r.get("competition"),
                                       source="upload"))
        return records, [], [f"skipped {bad} rows without date/score"] if bad else []
    if {"home", "away", "market"} <= keys:                               # odds / betslip rows
        for r in map(_k, rows):
            m = market_of(r.get("market"))
            if not m or not r.get("home") or not r.get("away"):
                bad += 1; continue
            odds_text = r.get("odds")
            selections.append(SlipSelection(home=canonical_team(r["home"]), away=canonical_team(r["away"]), market=m,
                                            line=float(r["line"]) if r.get("line") not in (None, "") else None,
                                            side=(r.get("side") or r.get("selection") or None),
                                            odds_text=None if odds_text in (None, "") else str(odds_text),
                                            odds=to_decimal(odds_text), raw_text=str(r)[:200]))
        return [], selections, [f"skipped {bad} rows with unknown market or missing teams"] if bad else []
    return [], [], [f"table columns not recognised ({', '.join(sorted(keys)[:8])}). Expected match results "
                    "(home, away, home_goals, away_goals, date) or odds (home, away, market, side, line, odds)."]


def chunk_text(text: str, size: int = CHUNK_CHARS) -> list[str]:
    paras, chunks, cur = [p.strip() for p in text.split("\n") if p.strip()], [], ""
    for p in paras:
        if len(cur) + len(p) + 1 > size and cur:
            chunks.append(cur); cur = ""
        cur = (cur + "\n" + p).strip() if len(p) < size else p[:size]
    if cur:
        chunks.append(cur)
    return chunks
