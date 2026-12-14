"""INTENT AGENT — turns free text into a typed Intent.

Rules first (free, deterministic, testable), LLM only when the rules cannot
find the teams or the market. Cheap path for the 80% case is a harness
decision: it keeps latency down and keeps the big models for real work.

Dates: explicit dates (2026-12-20, 20/12/2026, 20/12) and single-day words
(today, tonight, tomorrow, saturday ...) are turned into match_date.
Ranges such as "this weekend" stay None on purpose — the fixture lookup then
finds the next scheduled meeting instead of guessing Saturday vs Sunday."""
from __future__ import annotations

import re
from datetime import date, timedelta

from app.llm.client import ModelRouter, parse_json
from app.llm.prompts import intent_messages
from app.schemas import Intent, MarketQuery, MarketType, Task
from app.sources.teams import canonical_team, find_teams_in_text

VS_PATTERNS = [
    r"between (?P<a>.+?) and (?P<b>.+?)(?:[?.,]|\bon\b|\bin\b|\bfor\b|$)",
    r"(?P<a>[\w .'&-]+?)\s+(?:vs\.?|v\.?|versus|against|-|x)\s+(?P<b>[\w .'&-]+?)"
    r"(?:[?,]|\.(?!\d)|\bon\b|\bin\b|\bfor\b|\bwill\b|\bover\b|\bunder\b|\bwho\b|\bto\b|$)",
]
LEADING_NOISE = re.compile(
    r"^(?:what(?:'s| is)?|who|will|predict(?:ion)?|give me|tips?|odds|the|for|in|of|is|are|"
    r"how many|corners?|goals?|over|under|btts|both teams to score|h2h|head to head|"
    r"correct score|double chance|win(?:s|ner)?|match|game|between|\d+(?:\.\d+)?)\b\s*",
    re.I,
)
TRAILING_NOISE = re.compile(
    r"\s+(?:who|will|win(?:s|ner)?|over|under|corners?|goals?|btts|both|draw|result|odds|tips?|"
    r"prediction|predict|today|tonight|tomorrow|this|next|weekend|match|game|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|\d+(?:\.\d+)?)\b.*$",
    re.I,
)
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
Markets = list[MarketQuery]


def _clean_team(raw: str) -> str:
    s = raw.strip(" ?.,")
    prev = None
    while prev != s:  # strip leading filler words repeatedly
        prev = s
        s = LEADING_NOISE.sub("", s).strip()
    s = TRAILING_NOISE.sub("", s).strip(" ?.,")
    s = re.sub(r"^.*\b(?:in|for|of|between)\s+", "", s, flags=re.I)  # "a draw likely in KCCA" -> "KCCA"
    return s


def _find_date(q: str, today: date | None = None) -> date | None:
    """Single-day dates only. Returns None for ranges like 'this weekend'."""
    today = today or date.today()
    ql = q.lower()
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", q)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            pass
    m = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", q)  # dd/mm or dd/mm/yyyy
    if m:
        d, mo = int(m.group(1)), int(m.group(2))
        y = int(m.group(3)) if m.group(3) else today.year
        if y < 100:
            y += 2000
        try:
            out = date(y, mo, d)
            if not m.group(3) and out < today - timedelta(days=30):  # "05/01" asked in December -> next year
                out = date(y + 1, mo, d)
            return out
        except ValueError:
            pass
    if re.search(r"\b(today|tonight)\b", ql):
        return today
    if re.search(r"\btomorrow\b", ql):
        return today + timedelta(days=1)
    m = re.search(r"\b(next\s+)?(" + "|".join(WEEKDAYS) + r")\b", ql)
    if m:
        ahead = (WEEKDAYS.index(m.group(2)) - today.weekday()) % 7
        if m.group(1) and ahead == 0:
            ahead = 7
        return today + timedelta(days=ahead)
    return None


def _find_teams(q: str) -> tuple[str | None, str | None]:
    known = find_teams_in_text(q)
    if len(known) >= 2:
        return known[0], known[1]
    for pat in VS_PATTERNS:
        m = re.search(pat, q, flags=re.I)
        if m:
            a, b = _clean_team(m.group("a")), _clean_team(m.group("b"))
            if a and b:
                return canonical_team(a), canonical_team(b)
    return None, None


def _find_markets(q: str, home: str | None, away: str | None) -> Markets:
    ql = q.lower()
    out: Markets = []
    is_corners = "corner" in ql
    for side, line in re.findall(r"\b(over|under)\s*(\d+(?:\.\d+)?)?", ql):
        if is_corners:
            out.append(MarketQuery(market=MarketType.corners_over_under, line=float(line or 9.5), side=side))
        else:
            out.append(MarketQuery(market=MarketType.over_under, line=float(line or 2.5), side=side))
    if is_corners and not any(m.market == MarketType.corners_over_under for m in out):
        out.append(MarketQuery(market=MarketType.corners_over_under, line=9.5, side=None))
    if re.search(r"\bbtts\b|both teams to score|gg\b|both score", ql):
        out.append(MarketQuery(market=MarketType.btts, side="yes"))
    if re.search(r"correct score|exact score|final score|scoreline", ql):
        out.append(MarketQuery(market=MarketType.correct_score))
    if "double chance" in ql:
        out.append(MarketQuery(market=MarketType.double_chance))
    if re.search(r"\bdraw\b", ql):
        out.append(MarketQuery(market=MarketType.result_1x2, side="draw"))
    if re.search(r"\bwin(s|ner)?\b|\bresult\b|\b1x2\b|who will", ql):
        side = None
        for team in (home, away):
            if team and re.search(rf"\b{re.escape(team.lower())}\b\s+(?:to\s+)?win", ql):
                side = team
        out.append(MarketQuery(market=MarketType.result_1x2, side=side))
    seen, uniq = set(), []
    for m in out:
        k = (m.market, m.line, m.side)
        if k not in seen:
            seen.add(k)
            uniq.append(m)
    return uniq


def parse_rules(question: str) -> Intent:
    q = question.strip()
    ql = q.lower()
    if re.search(r"\bfantasy\b|\bfpl\b|\bgame ?week\b|\bgw\s*\d+|\bsquad\b|team selection|pick my team", ql):
        gw = re.search(r"(?:game ?week|gw)\s*(\d{1,2})", ql)
        budget = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:m\b|mil|million)", ql)
        return Intent(task=Task.fantasy, gameweek=int(gw.group(1)) if gw else None,
                      budget=float(budget.group(1)) if budget else None, raw_question=q)
    home, away = _find_teams(q)
    markets = _find_markets(q, home, away)
    if home and away:
        task = Task.h2h_info if (re.search(r"head to head|\bh2h\b", ql) and not markets) else Task.match_prediction
        if not markets:
            markets = [MarketQuery(market=MarketType.result_1x2),
                       MarketQuery(market=MarketType.over_under, line=2.5),
                       MarketQuery(market=MarketType.btts, side="yes")]
        return Intent(task=task, home=home, away=away, markets=markets, raw_question=q,
                      match_date=_find_date(q))
    return Intent(task=Task.general, markets=markets, raw_question=q)


async def parse_intent(question: str, router: ModelRouter | None) -> tuple[Intent, str | None]:
    """Returns (intent, model_used). Falls back to the LLM only when needed."""
    intent = parse_rules(question)
    needs_llm = intent.task == Task.general and router is not None
    if not needs_llm:
        return intent, None
    res = await router.chat("intent", intent_messages(question), json_mode=True)
    data = parse_json(res.text)
    if not data:
        return intent, res.model
    try:
        llm_intent = Intent(**{**data, "raw_question": question, "parsed_by": "llm"})
    except Exception:
        return intent, res.model
    if llm_intent.home:
        llm_intent.home = canonical_team(llm_intent.home)
    if llm_intent.away:
        llm_intent.away = canonical_team(llm_intent.away)
    if llm_intent.task == Task.match_prediction and not llm_intent.markets:
        llm_intent.markets = [MarketQuery(market=MarketType.result_1x2)]
    if llm_intent.match_date is None:
        llm_intent.match_date = _find_date(question)
    return llm_intent, res.model