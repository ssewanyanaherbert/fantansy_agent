"""SYNTHETIC league generator — for tests and harness smoke runs only.

Simulates seasons from known team strengths, so we can check the model
recovers signal (beats the naive baseline) without network access.
Never ship predictions computed from this data.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from app.schemas import MatchRecord

TEAMS = ["Arsenal", "Chelsea", "Liverpool", "Man City", "Man United", "Tottenham", "Newcastle", "Aston Villa",
         "Brighton", "West Ham", "Everton", "Fulham", "Brentford", "Crystal Palace", "Wolves", "Bournemouth",
         "Nott'm Forest", "Leeds", "Burnley", "Sunderland"]


def simulate(seasons: int = 3, seed: int = 7, start: date | None = None) -> list[MatchRecord]:
    # end the last simulated season ~2 weeks ago so freshness checks behave like live data
    start = start or date.today() - timedelta(days=365 * (seasons - 1) + 150)
    rng = np.random.default_rng(seed)
    att = dict(zip(TEAMS, np.exp(rng.normal(0, 0.25, len(TEAMS)))))
    dfn = dict(zip(TEAMS, np.exp(rng.normal(0, 0.2, len(TEAMS)))))
    cor = dict(zip(TEAMS, np.exp(rng.normal(0, 0.15, len(TEAMS)))))
    out: list[MatchRecord] = []
    for s in range(seasons):
        fixtures = [(h, a) for h in TEAMS for a in TEAMS if h != a]
        rng.shuffle(fixtures)
        d0 = start + timedelta(days=365 * s)
        for i, (h, a) in enumerate(fixtures):
            d = d0 + timedelta(days=int(i / 10) * 7 // 2)
            lh, la = 1.38 * att[h] * dfn[a] * 1.12, 1.38 * att[a] * dfn[h] / 1.12
            ch, ca = 5.1 * cor[h] * 1.05, 5.1 * cor[a] / 1.05
            nb = lambda mu: int(rng.negative_binomial(40, 40 / (40 + mu)))
            out.append(MatchRecord(match_date=d, competition="SYN", home=h, away=a,
                                   home_goals=int(rng.poisson(lh)), away_goals=int(rng.poisson(la)),
                                   home_corners=nb(ch), away_corners=nb(ca), source="synthetic"))
        # small strength drift between seasons
        for t in TEAMS:
            att[t] *= float(np.exp(rng.normal(0, 0.05)))
            dfn[t] *= float(np.exp(rng.normal(0, 0.05)))
    return sorted(out, key=lambda r: r.match_date)
