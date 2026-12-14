"""DATA VALIDATOR — rejects or repairs data before any maths touches it.

Errors  -> loop back to the data agent (with a hint about what to fetch).
Warnings-> carried through to the risk score and the user-facing answer.

Change (Dec 2026): source failures are no longer copied raw into the answer
(e.g. "HTTPStatusError: Client error '403 Forbidden' for url 'https"). Users
now see a short, plain message such as "live fixture data unavailable (access
denied)"; the full technical error goes to the logs instead. Message prefixes
used by the critic/risk steps ("thin_history:", "days old",
"no data source responded") are unchanged."""
from __future__ import annotations

import logging
from datetime import date, timedelta

from app import config
from app.schemas import MatchBundle, MatchRecord, ValidationReport

log = logging.getLogger("pipeline.validator")
Records = list[MatchRecord]

MAX_GOALS_PLAUSIBLE = 13
MAX_CORNERS_PLAUSIBLE = 25
STALE_AFTER_DAYS = 75

# user-facing names for each data source
SOURCE_LABELS = {
    "api": "live fixture data",
    "scraper": "web fallback data",
    "db": "match history database",
    "upload": "your uploaded file",
}

# (text found in the raw error, short reason shown to the user) — first match wins
ERROR_REASONS = [
    (("do not have access to this season", "plan"), "not included in the current data plan"),
    (("401", "403", "forbidden", "unauthorized", "token", "application key"), "access denied"),
    (("429", "too many requests", "request limit", "requests limit", "ratelimit"), "daily request limit reached"),
    (("timeout", "timed out"), "timed out"),
    (("connecterror", "connection", "name or service", "temporary failure in name resolution", "unreachable"),
     "could not connect"),
    (("not set",), "not configured"),
    (("team not found",), "team not recognised by the source"),
    (("robots.txt", "no match_url"), "not available for this match"),
    (("500", "502", "503", "504", "bad gateway", "service unavailable"), "service temporarily down"),
]


def _source_label(name: str) -> str:
    return SOURCE_LABELS.get(name, f"{name} data")


def _reason(raw: str) -> str:
    low = raw.lower()
    for needles, reason in ERROR_REASONS:
        if any(n in low for n in needles):
            return reason
    return "temporarily unavailable"


def _friendly(name: str, raw: str) -> str:
    """'api', 'HTTPStatusError: ... 403 Forbidden ...' -> 'live fixture data unavailable (access denied)'"""
    return f"{_source_label(name)} unavailable ({_reason(raw)})"


def _plausible(r: MatchRecord, today: date) -> str | None:
    if r.match_date > today:
        return "future-dated result"
    if not (0 <= r.home_goals <= MAX_GOALS_PLAUSIBLE and 0 <= r.away_goals <= MAX_GOALS_PLAUSIBLE):
        return "implausible score"
    for c in (r.home_corners, r.away_corners):
        if c is not None and not (0 <= c <= MAX_CORNERS_PLAUSIBLE):
            return "implausible corners"
    if r.home == r.away:
        return "team plays itself"
    return None


def validate(bundle: MatchBundle, today: date | None = None) -> tuple[MatchBundle, ValidationReport]:
    today = today or date.today()
    rep = ValidationReport(ok=True)
    fx = bundle.fixture

    def clean(rows: Records, must_include: set[str]) -> Records:
        kept = []
        for r in rows:
            problem = _plausible(r, today)
            if problem is None and not must_include.issubset({r.home, r.away}):
                problem = "row does not involve the expected team"
            if problem:
                rep.removed_records += 1
                continue
            if r.source.startswith("conflict:"):
                rep.conflicts += 1
            kept.append(r)
        return kept

    bundle.h2h = clean(bundle.h2h, {fx.home, fx.away})
    bundle.home_recent = clean(bundle.home_recent, {fx.home})
    bundle.away_recent = clean(bundle.away_recent, {fx.away})

    # full technical details go to the logs only
    for k, v in bundle.source_errors.items():
        log.warning("source %s failed for %s v %s: %s", k, fx.home, fx.away, v)

    if not bundle.sources_used:
        rep.errors.append("no data source responded: " +
                          "; ".join(_friendly(k, v) for k, v in bundle.source_errors.items()))
    for side, rows in (("home", bundle.home_recent), ("away", bundle.away_recent)):
        team = fx.home if side == "home" else fx.away
        if len(rows) < config.MIN_RECENT_MATCHES:
            rep.errors.append(f"thin_history:{side}: only {len(rows)} recent matches for {team}")
        elif (today - rows[-1].match_date) > timedelta(days=STALE_AFTER_DAYS):
            rep.warnings.append(f"latest {team} match is {(today - rows[-1].match_date).days} days old")
    if not bundle.h2h:
        rep.warnings.append("no head-to-head history; prediction relies on current form only")
    elif len(bundle.h2h) < 3:
        rep.warnings.append(f"only {len(bundle.h2h)} head-to-head meetings — H2H weight kept low")
    if rep.conflicts:
        rep.warnings.append(f"{rep.conflicts} matches had conflicting scores between sources (kept the licensed source)")
    if rep.removed_records:
        rep.warnings.append(f"removed {rep.removed_records} invalid rows")
    corner_rows = [r for r in bundle.home_recent + bundle.away_recent if r.home_corners is not None]
    if len(corner_rows) < 4:
        rep.warnings.append("little corner data — corner estimates lean on league averages")
    for k, v in bundle.source_errors.items():
        rep.warnings.append(_friendly(k, v))
    rep.ok = not rep.errors
    return bundle, rep