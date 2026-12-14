"""FANTASY — expected points per player for a gameweek + squad optimiser.

xPts = blended per-match points (season PPG and recent form)
       x availability (injury/suspension flags)
       x minutes reliability
       x sum over the player's fixtures that GW of a difficulty multiplier
       (so double gameweeks count twice, blank gameweeks are zero)
Then an integer linear programme picks the 15-man squad, starting XI and
captain together, under FPL rules (budget, 2/5/5/3, max 3 per club, valid
formation). Solved exactly with CBC via PuLP in well under a second.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pulp

from app import config

POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
SQUAD_SLOTS = {1: 2, 2: 5, 3: 5, 4: 3}
XI_RANGE = {1: (1, 1), 2: (3, 5), 3: (2, 5), 4: (1, 3)}
DIFFICULTY_MULT = {1: 1.20, 2: 1.10, 3: 1.00, 4: 0.88, 5: 0.78}


@dataclass
class Player:
    id: int
    name: str
    team: str
    position: int                   # 1..4
    price: float                    # in millions
    ppg: float
    form: float
    minutes: int
    status: str = "a"               # a, d, i, s, u
    chance_next: int | None = None
    fixture_difficulties: list[int] = field(default_factory=list)   # this GW; [] = blank
    xpts: float = 0.0


def expected_points(p: Player, finished_gws: int) -> float:
    base = 0.55 * p.ppg + 0.45 * p.form
    if p.chance_next is not None:
        avail = p.chance_next / 100
    else:
        avail = {"a": 1.0, "d": 0.5}.get(p.status, 0.0)
    reliability = min(1.0, p.minutes / (90 * max(finished_gws, 1)))
    fixtures = sum(DIFFICULTY_MULT.get(d, 1.0) for d in p.fixture_difficulties)
    return round(base * avail * (0.5 + 0.5 * reliability) * fixtures, 3)


def _binary(prob: "pulp.LpProblem", name: str):
    """Works on PuLP 2.x/3.x (LpVariable(cat=...)) and 4.x (prob.add_variable)."""
    if hasattr(prob, "add_variable"):
        return prob.add_variable(name, lowBound=0, upBound=1, cat="Binary")
    return pulp.LpVariable(name, cat="Binary")


@dataclass
class SquadResult:
    squad: list[Player]
    starting: list[Player]
    bench: list[Player]
    captain: Player
    vice_captain: Player
    cost: float
    expected_points: float
    formation: str
    status: str


def optimise(players: list[Player], budget: float = config.FPL_BUDGET,
             max_per_club: int = config.FPL_MAX_PER_CLUB, bench_weight: float = config.FPL_BENCH_WEIGHT,
             exclude_ids: set[int] | None = None, force_ids: set[int] | None = None) -> SquadResult:
    pool = [p for p in players if p.id not in (exclude_ids or set())]
    prob = pulp.LpProblem("fpl", pulp.LpMaximize)
    x = {p.id: _binary(prob, f"x_{p.id}") for p in pool}       # in squad
    s = {p.id: _binary(prob, f"s_{p.id}") for p in pool}       # starts
    c = {p.id: _binary(prob, f"c_{p.id}") for p in pool}       # captain
    prob += pulp.lpSum(p.xpts * s[p.id] + p.xpts * c[p.id] + bench_weight * p.xpts * (x[p.id] - s[p.id]) for p in pool)
    prob += pulp.lpSum(x.values()) == 15
    prob += pulp.lpSum(s.values()) == 11
    prob += pulp.lpSum(c.values()) == 1
    prob += pulp.lpSum(p.price * x[p.id] for p in pool) <= budget
    for pos, n in SQUAD_SLOTS.items():
        prob += pulp.lpSum(x[p.id] for p in pool if p.position == pos) == n
        lo, hi = XI_RANGE[pos]
        prob += pulp.lpSum(s[p.id] for p in pool if p.position == pos) >= lo
        prob += pulp.lpSum(s[p.id] for p in pool if p.position == pos) <= hi
    for club in {p.team for p in pool}:
        prob += pulp.lpSum(x[p.id] for p in pool if p.team == club) <= max_per_club
    for p in pool:
        prob += s[p.id] <= x[p.id]
        prob += c[p.id] <= s[p.id]
        if force_ids and p.id in force_ids:
            prob += x[p.id] == 1
    status = pulp.LpStatus[prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=20))]
    if status != "Optimal":
        raise ValueError(f"no valid squad under these constraints ({status})")

    squad = [p for p in pool if x[p.id].value() > 0.5]
    starting = sorted([p for p in squad if s[p.id].value() > 0.5], key=lambda p: (p.position, -p.xpts))
    bench_out = sorted([p for p in squad if s[p.id].value() < 0.5 and p.position != 1], key=lambda p: -p.xpts)
    bench_gk = [p for p in squad if s[p.id].value() < 0.5 and p.position == 1]
    captain = next(p for p in squad if c[p.id].value() > 0.5)
    vice = sorted([p for p in starting if p.id != captain.id], key=lambda p: -p.xpts)[0]
    form = "-".join(str(sum(1 for p in starting if p.position == k)) for k in (2, 3, 4))
    return SquadResult(squad=squad, starting=starting, bench=bench_gk + bench_out, captain=captain,
                       vice_captain=vice, cost=round(sum(p.price for p in squad), 1),
                       expected_points=round(sum(p.xpts for p in starting) + captain.xpts, 2),
                       formation=form, status=status)
