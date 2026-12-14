"""API source — API-Football (api-sports.io). Licensed data with H2H, fixtures,
per-match statistics (corners) and line-ups. Preferred over scraping.

Changes (Dec 2026):
  * Errors from the API (bad key, quota used up, plan restrictions) are no
    longer swallowed. API-Football answers HTTP 200 with an "errors" field, so
    they used to look like "no fixture found". They are now raised and logged.
  * Team lookup is stricter: football-data names such as "Man United" are
    searched as "Manchester United", and the result is matched on the canonical
    name (not just res[0], which could be "Arsenal W" or another club).
  * If the plan rejects the next/last parameters, it falls back to a date-window
    query for the current season.
  * Corner-stat calls are configurable (API_FOOTBALL_MAX_STAT_CALLS, default 3)
    because each one costs a request and the free plan allows 100 a day.
"""
from __future__ import annotations

import logging
import os
import re
from datetime import date, datetime, timedelta

import httpx

from app import config
from app.schemas import FixtureInfo, MatchRecord
from app.sources.teams import canonical_team

log = logging.getLogger("sources.api_football")
Records = list[MatchRecord]

MAX_STAT_CALLS = int(os.getenv("API_FOOTBALL_MAX_STAT_CALLS", "3"))  # corners need one call per fixture
FIXTURE_WINDOW_DAYS = 21   # fallback window for upcoming fixtures
HISTORY_WINDOW_DAYS = 400  # fallback window for recent results

# football-data.co.uk short names -> names API-Football's /teams?search understands
SEARCH_ALIASES = {
    "Man United": "Manchester United", "Man City": "Manchester City",
    "Nott'm Forest": "Nottingham Forest", "Nottm Forest": "Nottingham Forest",
    "Wolves": "Wolverhampton", "Spurs": "Tottenham", "Newcastle": "Newcastle",
    "Sheffield Weds": "Sheffield Wednesday", "Sheffield United": "Sheffield Utd",
    "West Brom": "West Brom", "QPR": "QPR", "Leicester": "Leicester",
    "Ath Madrid": "Atletico Madrid", "Ath Bilbao": "Athletic Club", "Betis": "Real Betis",
    "Sociedad": "Real Sociedad", "Celta": "Celta Vigo", "Espanol": "Espanyol", "Vallecano": "Rayo Vallecano",
    "Inter": "Inter", "Milan": "AC Milan", "Roma": "AS Roma",
    "Bayern Munich": "Bayern", "Dortmund": "Borussia Dortmund", "M'gladbach": "Monchengladbach",
    "Ein Frankfurt": "Eintracht Frankfurt", "Leverkusen": "Bayer Leverkusen", "RB Leipzig": "Leipzig",
    "Paris SG": "Paris Saint Germain", "St Etienne": "Saint Etienne",
}


class APIFootballError(RuntimeError):
    pass


def _season_for(d: date) -> int:
    """European season label used by API-Football: Aug 2026 – May 2027 -> 2026."""
    return d.year if d.month >= 7 else d.year - 1


def _plan_blocked(err: APIFootballError) -> bool:
    msg = str(err).lower()
    return "plan" in msg or "parameter" in msg or "do not have access" in msg


class APIFootballSource:
    name = "api"

    def __init__(self, key: str = config.API_FOOTBALL_KEY, base: str = config.API_FOOTBALL_URL):
        self.key, self.base = key, base.rstrip("/")
        self._ids: dict[str, int] = {}

    @property
    def enabled(self) -> bool:
        return bool(self.key)

    # ------------------------------------------------------------------ http
    async def _get(self, client: httpx.AsyncClient, path: str, **params) -> list:
        r = await client.get(f"{self.base}{path}", params=params, headers={"x-apisports-key": self.key})
        r.raise_for_status()
        body = r.json()
        errors = body.get("errors")
        if errors:  # {} / [] when fine; dict or list of messages when not
            msg = "; ".join(f"{k}: {v}" for k, v in errors.items()) if isinstance(errors, dict) else str(errors)
            raise APIFootballError(f"{path} {params}: {msg}")
        return body.get("response", [])

    # ------------------------------------------------------------------ teams
    async def _team_id(self, client, name: str) -> int | None:
        if name in self._ids:
            return self._ids[name]
        target = canonical_team(name)
        terms = [SEARCH_ALIASES.get(name), name]
        for term in [t for t in dict.fromkeys(terms) if t]:
            q = re.sub(r"[^A-Za-z0-9 ]", " ", term).strip()  # search accepts letters, digits, spaces only
            if len(q) < 3:
                continue
            res = await self._get(client, "/teams", search=q)
            clubs = [x for x in res if not x["team"].get("national")]
            exact = [x for x in clubs if canonical_team(x["team"]["name"]) == target]
            # women's / youth sides share the name; prefer the plain senior name
            plain = [x for x in clubs if not re.search(r"\b(W|U\d{2}|II|B)\b", x["team"]["name"])]
            pick = (exact or plain or clubs or [None])[0]
            if pick:
                self._ids[name] = pick["team"]["id"]
                log.info("team %r -> %s (id %s)", name, pick["team"]["name"], pick["team"]["id"])
                return self._ids[name]
        log.warning("team %r not found in API-Football", name)
        return None

    # ------------------------------------------------------------------ fixtures
    async def _team_fixtures(self, client, team_id: int, *, upcoming: bool, n: int) -> list:
        """next/last n fixtures; falls back to a dated window if the plan blocks next/last."""
        try:
            return await self._get(client, "/fixtures", team=team_id, **({"next": n} if upcoming else {"last": n}))
        except APIFootballError as e:
            if not _plan_blocked(e):
                raise
            log.info("next/last not allowed on this plan, using a date window (%s)", e)
        today = date.today()
        if upcoming:
            start, end = today, today + timedelta(days=FIXTURE_WINDOW_DAYS)
        else:
            start, end = today - timedelta(days=HISTORY_WINDOW_DAYS), today
        out = []
        for season in sorted({_season_for(start), _season_for(end)}):
            out += await self._get(client, "/fixtures", team=team_id, season=season,
                                   **{"from": max(start, date(season, 7, 1)).isoformat(),
                                      "to": min(end, date(season + 1, 6, 30)).isoformat()})
        out.sort(key=lambda f: f["fixture"]["date"])
        return out[:n] if upcoming else out[-n:]

    @staticmethod
    def _to_record(f: dict) -> tuple[MatchRecord, int] | None:
        g = f.get("goals", {})
        if g.get("home") is None or g.get("away") is None:
            return None  # not played yet
        return MatchRecord(
            match_date=datetime.fromisoformat(f["fixture"]["date"].replace("Z", "+00:00")).date(),
            competition=f.get("league", {}).get("name"),
            home=canonical_team(f["teams"]["home"]["name"]),
            away=canonical_team(f["teams"]["away"]["name"]),
            home_goals=g["home"], away_goals=g["away"], source="api",
        ), f["fixture"]["id"]

    async def _add_corners(self, client, pairs: list) -> Records:
        out = []
        for i, (rec, fid) in enumerate(pairs):
            if i < MAX_STAT_CALLS:
                try:
                    stats = await self._get(client, "/fixtures/statistics", fixture=fid)
                    corners = {canonical_team(s["team"]["name"]): next(
                        (x["value"] for x in s["statistics"] if x["type"] == "Corner Kicks"), None) for s in stats}
                    rec.home_corners = corners.get(rec.home)
                    rec.away_corners = corners.get(rec.away)
                except Exception as e:
                    log.debug("corners for fixture %s skipped: %s", fid, e)
            out.append(rec)
        return out

    # ------------------------------------------------------------------ public
    async def find_fixture(self, home: str, away: str, on_date=None) -> FixtureInfo | None:
        """Next scheduled meeting (gives kick-off time for cache TTLs).
        Never raises: the agent still predicts without a kick-off."""
        if not self.enabled:
            log.info("fixture lookup skipped: API_FOOTBALL_KEY not set")
            return None
        try:
            async with httpx.AsyncClient(timeout=config.SOURCE_TIMEOUT_S) as client:
                hid = await self._team_id(client, home)
                if not hid:
                    return None
                want = {canonical_team(home), canonical_team(away)}
                for f in await self._team_fixtures(client, hid, upcoming=True, n=10):
                    names = {canonical_team(f["teams"]["home"]["name"]), canonical_team(f["teams"]["away"]["name"])}
                    ko = datetime.fromisoformat(f["fixture"]["date"].replace("Z", "+00:00"))
                    if names == want and (on_date is None or ko.date() == on_date):
                        return FixtureInfo(home=canonical_team(f["teams"]["home"]["name"]),
                                           away=canonical_team(f["teams"]["away"]["name"]),
                                           kickoff=ko, competition=f["league"]["name"],
                                           venue=(f["fixture"].get("venue") or {}).get("name"),
                                           fixture_id=str(f["fixture"]["id"]))
                log.info("no upcoming %s v %s fixture found%s", home, away, f" on {on_date}" if on_date else "")
        except Exception as e:
            log.warning("fixture lookup failed for %s v %s: %s", home, away, e)
        return None

    async def fetch(self, fx: FixtureInfo, lookback_mult: int = 1) -> dict:
        if not self.enabled:
            raise RuntimeError("API_FOOTBALL_KEY not set")
        n = config.RECENT_MATCHES * lookback_mult
        async with httpx.AsyncClient(timeout=config.SOURCE_TIMEOUT_S) as client:
            hid, aid = await self._team_id(client, fx.home), await self._team_id(client, fx.away)
            if not hid or not aid:
                raise RuntimeError(f"team not found in API: {fx.home if not hid else fx.away}")
            try:
                h2h_raw = await self._get(client, "/fixtures/headtohead", h2h=f"{hid}-{aid}", last=10 * lookback_mult)
            except APIFootballError as e:
                if not _plan_blocked(e):
                    raise
                h2h_raw = (await self._get(client, "/fixtures/headtohead", h2h=f"{hid}-{aid}"))[-10 * lookback_mult:]
            hr_raw = await self._team_fixtures(client, hid, upcoming=False, n=n)
            ar_raw = await self._team_fixtures(client, aid, upcoming=False, n=n)
            conv = lambda raw: [p for p in (self._to_record(f) for f in raw) if p]
            h2h = await self._add_corners(client, conv(h2h_raw)[::-1])  # newest first -> corners for recent games
            return {"h2h": h2h,
                    "home_recent": [r for r, _ in conv(hr_raw)],
                    "away_recent": [r for r, _ in conv(ar_raw)]}