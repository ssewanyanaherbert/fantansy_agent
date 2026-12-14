"""DB source — local match history (Postgres in production, in-memory for tests).

This is the fastest and most reliable source, so the data agent always asks it.
It is fed by app/jobs/ingest_history.py (football-data.co.uk CSVs carry goals
AND corners for ~20 leagues back to the 2000s, which is what the corners model
and the backtest harness need)."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Protocol

from app import config
from app.schemas import FixtureInfo, MatchRecord


class HistoryStore(Protocol):
    async def h2h(self, a: str, b: str, since: date, before: date) -> list[MatchRecord]: ...
    async def recent(self, team: str, n: int, before: date) -> list[MatchRecord]: ...


class InMemoryHistory:
    def __init__(self, records: list[MatchRecord]):
        self.records = sorted(records, key=lambda r: r.match_date)

    async def h2h(self, a, b, since, before):
        return [r for r in self.records if since <= r.match_date < before and {r.home, r.away} == {a, b}]

    async def recent(self, team, n, before):
        rows = [r for r in self.records if r.match_date < before and team in (r.home, r.away)]
        return rows[-n:]


class PostgresHistory:
    def __init__(self, dsn: str = config.POSTGRES_DSN):
        self.dsn = dsn
        self._pool = None

    async def _p(self):
        if self._pool is None:
            import asyncpg
            self._pool = await asyncpg.create_pool(self.dsn, min_size=1, max_size=8)
        return self._pool

    @staticmethod
    def _row(r) -> MatchRecord:
        return MatchRecord(match_date=r["match_date"], competition=r["competition"], home=r["home"],
                           away=r["away"], home_goals=r["home_goals"], away_goals=r["away_goals"],
                           home_corners=r["home_corners"], away_corners=r["away_corners"], source="db")

    async def h2h(self, a, b, since, before):
        pool = await self._p()
        rows = await pool.fetch(
            """SELECT * FROM matches WHERE match_date >= $3 AND match_date < $4
               AND ((home=$1 AND away=$2) OR (home=$2 AND away=$1)) ORDER BY match_date""", a, b, since, before)
        return [self._row(r) for r in rows]

    async def recent(self, team, n, before):
        pool = await self._p()
        rows = await pool.fetch(
            """SELECT * FROM (SELECT * FROM matches WHERE (home=$1 OR away=$1) AND match_date < $3
               ORDER BY match_date DESC LIMIT $2) t ORDER BY match_date""", team, n, before)
        return [self._row(r) for r in rows]


class DBSource:
    name = "db"

    def __init__(self, store: HistoryStore):
        self.store = store

    async def fetch(self, fx: FixtureInfo, lookback_mult: int = 1) -> dict:
        before = (fx.kickoff.date() if fx.kickoff else date.today())
        since = before - timedelta(days=365 * config.H2H_LOOKBACK_YEARS * lookback_mult)
        n = config.RECENT_MATCHES * lookback_mult
        return {
            "h2h": await self.store.h2h(fx.home, fx.away, since, before),
            "home_recent": await self.store.recent(fx.home, n, before),
            "away_recent": await self.store.recent(fx.away, n, before),
        }


class UploadSource(DBSource):
    """Match history the user attached to this request (CSV/JSON). Request-scoped:
    it is merged with the other sources for this answer only, never written to the DB."""
    name = "upload"

    def __init__(self, records: list[MatchRecord]):
        super().__init__(InMemoryHistory(records))
