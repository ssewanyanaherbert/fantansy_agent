import random
from collections import Counter

import pytest

from app.fantasy.optimizer import Player, expected_points, optimise

CLUBS = [f"Club{i}" for i in range(20)]


def pool(seed=1):
    rng = random.Random(seed)
    players, pid = [], 0
    for club in CLUBS:
        for pos, n in ((1, 2), (2, 5), (3, 5), (4, 3)):
            for _ in range(n):
                pid += 1
                p = Player(id=pid, name=f"P{pid}", team=club, position=pos,
                           price=round(rng.uniform(4.0, 12.5 if pos > 1 else 6.0), 1),
                           ppg=rng.uniform(1, 7), form=rng.uniform(0, 9), minutes=rng.randint(0, 900),
                           status=rng.choice("aaaaaadi"), fixture_difficulties=[rng.randint(2, 5)])
                p.xpts = expected_points(p, finished_gws=10)
                players.append(p)
    return players


def test_squad_obeys_fpl_rules():
    res = optimise(pool(), budget=100.0)
    assert len(res.squad) == 15 and len(res.starting) == 11 and res.cost <= 100.0
    assert Counter(p.position for p in res.squad) == {1: 2, 2: 5, 3: 5, 4: 3}
    assert max(Counter(p.team for p in res.squad).values()) <= 3
    xi = Counter(p.position for p in res.starting)
    assert xi[1] == 1 and 3 <= xi[2] <= 5 and 2 <= xi[3] <= 5 and 1 <= xi[4] <= 3
    assert res.captain in res.starting and res.captain.xpts == max(p.xpts for p in res.starting)


def test_injured_players_have_zero_xpts():
    p = Player(id=1, name="X", team="A", position=3, price=8, ppg=6, form=7, minutes=900, status="i")
    assert expected_points(p, 10) == 0


def test_blank_and_double_gameweeks():
    base = dict(id=1, name="X", team="A", position=3, price=8, ppg=5, form=5, minutes=900)
    blank = Player(**base, fixture_difficulties=[])
    double = Player(**base, fixture_difficulties=[3, 3])
    single = Player(**base, fixture_difficulties=[3])
    assert expected_points(blank, 10) == 0
    assert expected_points(double, 10) == pytest.approx(2 * expected_points(single, 10))


def test_impossible_budget_raises():
    with pytest.raises(ValueError):
        optimise(pool(), budget=30.0)
