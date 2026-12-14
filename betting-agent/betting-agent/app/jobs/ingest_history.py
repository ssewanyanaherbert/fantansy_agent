"""Load historical results (goals + corners) into Postgres.

Source: football-data.co.uk season CSVs (free; HC/AC columns = corners).
Run: docker compose --profile jobs run --rm ingest
Schedule it daily (Airflow DAG or cron) during the season.

Fix (Dec 2026): newer CSVs start with a UTF-8 byte-order mark. Decoding them as
latin-1 turned the first header "Div" into "ï»¿Div", so competition was saved
as NULL for every 2024/25+ row. Now:
  * the BOM is removed whichever way the file is decoded,
  * the league code from the URL is used when the Div column is missing/empty,
  * re-running the job back-fills competition (and corners) on existing rows
    instead of skipping them (ON CONFLICT ... DO UPDATE).
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

LEAGUES = [x.strip() for x in os.getenv("INGEST_LEAGUES", "E0,E1,SP1,I1,D1,F1").split(",") if x.strip()]  # EPL, Championship, LaLiga, Serie A, Bundesliga, Ligue 1
SEASONS = [x.strip() for x in os.getenv("INGEST_SEASONS", "2122,2223,2324,2425,2526,2627").split(",") if x.strip()]
URL_TEMPLATE = os.getenv("INGEST_URL_TEMPLATE", "https://www.football-data.co.uk/mmz4281/{season}/{league}.csv")
LOCAL_DIR = os.getenv("INGEST_LOCAL_DIR", "data/history")  # *.csv here are loaded too (offline mode)
POSTGRES_DSN = os.getenv("POSTGRES_DSN", "postgresql://bet:bet@postgres:5432/betting")
# =============================================================================

import asyncio
import csv
import glob
import io
import re
from datetime import datetime

import httpx

from app.schemas import MatchRecord
from app.sources.teams import canonical_team

BOM_MARKERS = ("\ufeff", "ï»¿")  # BOM decoded as utf-8 / as latin-1
Records = list[MatchRecord]


def _decode(raw: bytes) -> str:
    """UTF-8 first (handles the BOM), latin-1 as fallback for older files."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    for m in BOM_MARKERS:
        if text.startswith(m):
            text = text[len(m):]
    return text


def _date(s: str):
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(s.strip(), fmt).date()
        except ValueError:
            continue
    return None


def _int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _league_from_filename(path: str) -> str | None:
    """'E0.csv', 'E0_2526.csv', '2526_E0.csv' -> 'E0' (only if it is a configured league)."""
    for part in re.split(r"[_\-. ]", os.path.basename(path)):
        if part in LEAGUES:
            return part
    return None


def parse_football_data_csv(text: str, source: str = "csv", league: str | None = None) -> Records:
    out = []
    for m in BOM_MARKERS:
        if text.startswith(m):
            text = text[len(m):]
    for row in csv.DictReader(io.StringIO(text)):
        # normalise header names (stray BOM / spaces)
        row = {(k or "").strip().lstrip("\ufeff").replace("ï»¿", ""): v for k, v in row.items()}
        d = _date(row.get("Date", "") or "")
        hg, ag = _int(row.get("FTHG")), _int(row.get("FTAG"))
        if not d or hg is None or ag is None or not row.get("HomeTeam"):
            continue
        competition = (row.get("Div") or "").strip() or league
        out.append(MatchRecord(match_date=d, competition=competition, home=canonical_team(row["HomeTeam"]),
                               away=canonical_team(row["AwayTeam"]), home_goals=hg, away_goals=ag,
                               home_corners=_int(row.get("HC")), away_corners=_int(row.get("AC")), source=source))
    return out


async def collect() -> Records:
    rows: Records = []
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as c:
        for season in SEASONS:
            for lg in LEAGUES:
                url = URL_TEMPLATE.format(season=season, league=lg)
                try:
                    r = await c.get(url)
                    if r.status_code == 200:
                        got = parse_football_data_csv(_decode(r.content), league=lg)
                        rows += got
                        print(f"{lg} {season}: {len(got)} matches")
                    else:
                        print(f"skip {url}: HTTP {r.status_code}")
                except httpx.HTTPError as e:
                    print(f"skip {url}: {e}")
    for path in glob.glob(f"{LOCAL_DIR}/*.csv"):
        with open(path, "rb") as fh:
            text = _decode(fh.read())
        got = parse_football_data_csv(text, source=f"file:{os.path.basename(path)}",
                                      league=_league_from_filename(path))
        rows += got
        print(f"{path}: {len(got)} matches")
    return rows


async def load(rows: Records):
    import asyncpg
    conn = await asyncpg.connect(POSTGRES_DSN)
    try:
        await conn.executemany(
            """INSERT INTO matches (match_date, competition, home, away, home_goals, away_goals,
                                    home_corners, away_corners, source)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
               ON CONFLICT (match_date, home, away) DO UPDATE SET
                   competition  = COALESCE(NULLIF(matches.competition, ''), EXCLUDED.competition),
                   home_corners = COALESCE(matches.home_corners, EXCLUDED.home_corners),
                   away_corners = COALESCE(matches.away_corners, EXCLUDED.away_corners)""",
            [(r.match_date, r.competition, r.home, r.away, r.home_goals, r.away_goals,
              r.home_corners, r.away_corners, r.source) for r in rows])
    finally:
        await conn.close()


async def main():
    rows = await collect()
    missing = sum(1 for r in rows if not r.competition)
    await load(rows)
    print(f"loaded {len(rows)} rows ({missing} without competition)")


if __name__ == "__main__":
    asyncio.run(main())