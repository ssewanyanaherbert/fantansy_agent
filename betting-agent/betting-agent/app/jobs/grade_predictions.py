"""Production feedback loop: log -> grade -> calibration report.

Every answer the agent gives is logged to predictions_log (see log_prediction,
called from the API). After full time this job grades each row against the
`matches` table and prints a calibration table per market. If "60%" picks only
land 45% of the time in production, you will see it here before your users do.

Run daily after ingest_history:  docker compose --profile jobs run --rm ingest && \
                                 docker compose run --rm api python -m app.jobs.grade_predictions
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

POSTGRES_DSN  = os.getenv("POSTGRES_DSN", "postgresql://bet:bet@postgres:5432/betting")
GRADE_WINDOW_DAYS = int(os.getenv("GRADE_WINDOW_DAYS", "3"))   # match must be within N days of kickoff/log date
# =============================================================================

import asyncio
import re

from app.schemas import ChatResponse


def grade(selection: str, home: str, away: str, hg: int, ag: int, hc: int | None, ac: int | None) -> int | None:
    """1 = selection won, 0 = lost, None = push / cannot grade."""
    s = selection.lower()
    if s.startswith("home win"):
        return int(hg > ag)
    if s.startswith("away win"):
        return int(ag > hg)
    if s == "draw":
        return int(hg == ag)
    if s == "btts yes":
        return int(hg > 0 and ag > 0)
    if s == "btts no":
        return int(not (hg > 0 and ag > 0))
    m = re.match(r"(over|under) ([\d.]+) (goals|corners)", s)
    if m:
        side, line, kind = m.group(1), float(m.group(2)), m.group(3)
        total = hg + ag if kind == "goals" else (None if hc is None or ac is None else hc + ac)
        if total is None or total == line:
            return None
        return int(total > line) if side == "over" else int(total < line)
    m = re.match(r"(\d+)-(\d+)$", s)
    if m:
        return int((hg, ag) == (int(m.group(1)), int(m.group(2))))
    if s.endswith(" or draw"):
        team = s[:-8]
        return int(hg >= ag) if team == home.lower() else int(ag >= hg)
    if s == f"{home.lower()} or {away.lower()}":
        return int(hg != ag)
    return None


async def log_prediction(resp: ChatResponse, dsn: str = POSTGRES_DSN):
    """Fire-and-forget from the API. Never raises."""
    if not resp.answered or resp.cache_hit or not resp.intent:
        return
    try:
        import asyncpg
        conn = await asyncpg.connect(dsn, timeout=3)
        try:
            await conn.executemany(
                """INSERT INTO predictions_log (home, away, kickoff, market, selection, probability, confidence, models_used)
                   VALUES ($1,$2,$3,$4,$5,$6,$7,$8)""",
                [(resp.prediction.home, resp.prediction.away, resp.kickoff, a.market, a.selection, a.probability,
                  resp.risk.confidence if resp.risk else None, resp.models_used) for a in resp.answered])
        finally:
            await conn.close()
    except Exception:
        pass


async def main():
    import asyncpg
    conn = await asyncpg.connect(POSTGRES_DSN)
    try:
        pending = await conn.fetch(
            f"""SELECT p.id, p.selection, p.home, p.away, m.home AS mh, m.home_goals, m.away_goals,
                       m.home_corners, m.away_corners
                FROM predictions_log p
                JOIN matches m ON m.home IN (p.home, p.away) AND m.away IN (p.home, p.away)
                 AND m.match_date BETWEEN COALESCE(p.kickoff, p.created_at)::date
                                     AND COALESCE(p.kickoff, p.created_at)::date + {GRADE_WINDOW_DAYS}
                WHERE p.outcome IS NULL""")
        graded = 0
        for r in pending:
            # orient the score to the prediction's home/away
            same = r["mh"] == r["home"]
            hg, ag = (r["home_goals"], r["away_goals"]) if same else (r["away_goals"], r["home_goals"])
            hc, ac = (r["home_corners"], r["away_corners"]) if same else (r["away_corners"], r["home_corners"])
            out = grade(r["selection"], r["home"], r["away"], hg, ag, hc, ac)
            if out is not None:
                await conn.execute("UPDATE predictions_log SET outcome=$1, graded_at=now() WHERE id=$2", out, r["id"])
                graded += 1
        print(f"graded {graded} of {len(pending)} pending rows")
        rows = await conn.fetch(
            """SELECT market, width_bucket(probability, 0, 1, 10) AS b, count(*) n,
                      round(avg(probability), 3) AS avg_pred, round(avg(outcome), 3) AS observed
               FROM predictions_log WHERE outcome IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2""")
        for r in rows:
            print(f"{r['market']:<20} bucket {r['b']:>2}  n={r['n']:<5} predicted {r['avg_pred']}  observed {r['observed']}")
    finally:
        await conn.close()


if __name__ == "__main__":
    asyncio.run(main())
