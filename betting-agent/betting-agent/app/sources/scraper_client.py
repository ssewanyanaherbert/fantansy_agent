"""Scraper source — thin HTTP client for the separate `scraper` container.

The browser lives in its own container so a crashed/hung Chromium never takes
the API down, and so it can be switched off entirely (SCRAPER_ENABLED=false,
the default). Use it as a FALLBACK when the API has a gap, not as the main feed.
"""
from __future__ import annotations

import os

import httpx

from app import config
from app.schemas import FixtureInfo, MatchRecord
from app.sources.teams import canonical_team

SCRAPER_URL = os.getenv("SCRAPER_URL", "http://scraper:8100")


class ScraperSource:
    name = "scraper"

    @property
    def enabled(self) -> bool:
        return config.SCRAPER_ENABLED

    async def fetch(self, fx: FixtureInfo, lookback_mult: int = 1) -> dict:
        if not self.enabled:
            raise RuntimeError("scraper disabled (SCRAPER_ENABLED=false)")
        async with httpx.AsyncClient(timeout=config.SOURCE_TIMEOUT_S * 3) as c:
            r = await c.get(f"{SCRAPER_URL}/h2h", params={"home": fx.home, "away": fx.away,
                                                          "limit": 10 * lookback_mult})
            r.raise_for_status()
            rows = r.json().get("matches", [])
        recs = []
        for m in rows:
            recs.append(MatchRecord(match_date=m["date"], home=canonical_team(m["home"]),
                                    away=canonical_team(m["away"]), home_goals=m["home_goals"],
                                    away_goals=m["away_goals"], competition=m.get("competition"),
                                    source=f"scraper:{m.get('site', '?')}"))
        return {"h2h": recs, "home_recent": [], "away_recent": []}
