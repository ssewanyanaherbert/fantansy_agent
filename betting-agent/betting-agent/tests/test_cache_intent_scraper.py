from datetime import datetime, timedelta, timezone

from app import config
from app.pipeline.cache_router import CacheRouter
from app.pipeline.intent import parse_rules
from scraper_service.main import parse_rows


def test_cache_key_distinguishes_lines():
    a = parse_rules("Arsenal vs Chelsea over 2.5").canonical_key()
    b = parse_rules("Arsenal vs Chelsea over 3.5").canonical_key()
    c = parse_rules("arsenal v chelsea over 2.5 goals").canonical_key()
    assert a != b and a == c


def test_ttl_follows_kickoff():
    now = datetime(2026, 10, 11, 12, tzinfo=timezone.utc)
    far = CacheRouter.ttl_for(now + timedelta(days=3), now)
    near = CacheRouter.ttl_for(now + timedelta(minutes=70), now)
    live = CacheRouter.ttl_for(now - timedelta(minutes=10), now)
    assert far == config.CACHE_MAX_TTL_S and near == 300 and live == 120


def test_scraper_row_parser():
    raw = [{"date": "14.09.25", "home": "Arsenal ", "away": "Chelsea", "result": ["2", "1"], "competition": "PL"},
           {"date": "bad", "home": "A", "away": "B", "result": ["1", "1"]},
           {"date": "01.03.25", "home": "Chelsea", "away": "Arsenal", "result": ["-", "-"]}]
    rows = parse_rows(raw, "flashscore", "%d.%m.%y")
    assert rows == [{"date": "2025-09-14", "home": "Arsenal", "away": "Chelsea", "home_goals": 2,
                     "away_goals": 1, "competition": "PL", "site": "flashscore"}]


def test_unknown_teams_and_generic_words():
    i = parse_rules("Busoga United vs Mbarara City corners")
    assert (i.home, i.away) == ("Busoga United", "Mbarara City")
    assert parse_rules("is there anything new on the sun?").task.value == "general"


def test_grading_rules():
    from app.jobs.grade_predictions import grade
    g = lambda sel, hg, ag, hc=None, ac=None: grade(sel, "Arsenal", "Chelsea", hg, ag, hc, ac)
    assert g("Home win (Arsenal)", 2, 1) == 1 and g("Draw", 2, 1) == 0
    assert g("Over 2.5 goals", 2, 1) == 1 and g("Under 2.5 goals", 2, 1) == 0
    assert g("Over 3.0 goals", 2, 1) is None                        # push
    assert g("Over 9.5 corners", 0, 0, 6, 5) == 1 and g("Over 9.5 corners", 0, 0) is None
    assert g("BTTS Yes", 1, 1) == 1 and g("2-1", 2, 1) == 1
    assert g("Chelsea or draw", 1, 1) == 1 and g("Arsenal or Chelsea", 1, 1) == 0
