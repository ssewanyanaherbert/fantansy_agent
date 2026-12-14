"""DATA AGENT — fans out to API, Scraper and DB in parallel and merges.

Each source gets its own timeout; one slow or broken source never blocks the
others (failures are recorded in bundle.source_errors for the validator and
the trace). The loop can call this again with `lookback_mult` raised or
`force_sources` set when the critic says the data was too thin."""
from __future__ import annotations

import asyncio

from app import config
from app.schemas import FixtureInfo, MatchBundle, MatchRecord

SOURCE_PRIORITY = {"api": 0, "db": 1, "upload": 2, "scraper": 3}     # tie-break for duplicate rows


class DataAgent:
    def __init__(self, sources: list):
        self.sources = sources

    async def _one(self, src, fx: FixtureInfo, mult: int):
        return src.name, await asyncio.wait_for(src.fetch(fx, mult), timeout=config.SOURCE_TIMEOUT_S * (1 + mult))

    async def gather(self, fx: FixtureInfo, lookback_mult: int = 1,
                     skip: set[str] | None = None, extra: list | None = None) -> MatchBundle:
        """`extra` = request-scoped sources, e.g. match history the user uploaded."""
        active = [s for s in self.sources + list(extra or [])
                  if getattr(s, "enabled", True) and s.name not in (skip or set())]
        results = await asyncio.gather(*(self._one(s, fx, lookback_mult) for s in active), return_exceptions=True)
        bundle = MatchBundle(fixture=fx, lookback_multiplier=lookback_mult)
        parts = {"h2h": [], "home_recent": [], "away_recent": []}
        for src, res in zip(active, results):
            if isinstance(res, BaseException):
                bundle.source_errors[src.name] = f"{type(res).__name__}: {res}"[:200]
                continue
            name, data = res
            bundle.sources_used.append(name)
            for k in parts:
                parts[k].extend(data.get(k, []))
        bundle.h2h = merge(parts["h2h"])
        bundle.home_recent = merge(parts["home_recent"])[-config.RECENT_MATCHES * lookback_mult:]
        bundle.away_recent = merge(parts["away_recent"])[-config.RECENT_MATCHES * lookback_mult:]
        return bundle


def merge(rows: list[MatchRecord]) -> list[MatchRecord]:
    """Dedupe by (date, home, away). Keep the higher-priority source's score but
    fill missing corners from any source that has them. Conflicting scores are
    left in for the validator to see (marked via source='conflict:...')."""
    by_key: dict[tuple, MatchRecord] = {}
    for r in sorted(rows, key=lambda r: SOURCE_PRIORITY.get(r.source.split(":")[0], 9)):
        k = (r.match_date, r.home, r.away)
        if k not in by_key:
            by_key[k] = r.model_copy()
            continue
        kept = by_key[k]
        if (kept.home_goals, kept.away_goals) != (r.home_goals, r.away_goals):
            kept.source = f"conflict:{kept.source}|{r.source}"
        if kept.home_corners is None and r.home_corners is not None:
            kept.home_corners, kept.away_corners = r.home_corners, r.away_corners
    return sorted(by_key.values(), key=lambda r: r.match_date)
