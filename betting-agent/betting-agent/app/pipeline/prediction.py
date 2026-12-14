"""PREDICTION ENGINE — statistics, not the LLM, produce every number.

Goals: Dixon-Coles adjusted bivariate Poisson score matrix -> 1X2, double
chance, totals (any line, pushes on whole lines), BTTS, team totals, correct
score. Corners: negative binomial on total corners (corner counts are
over-dispersed vs Poisson).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import nbinom, poisson

from app import config
from app.schemas import Features, MarketPrediction, MarketQuery, MarketType, Prediction

STANDARD_GOAL_LINES = (1.5, 2.5, 3.5)
STANDARD_CORNER_LINES = (8.5, 9.5, 10.5)


def score_matrix(lh: float, la: float, rho: float = config.DC_RHO, n: int = config.MAX_GOALS) -> np.ndarray:
    g = np.arange(n + 1)
    m = np.outer(poisson.pmf(g, lh), poisson.pmf(g, la))
    tau = np.ones_like(m)
    tau[0, 0] = 1 - lh * la * rho
    tau[0, 1] = 1 + lh * rho
    tau[1, 0] = 1 + la * rho
    tau[1, 1] = 1 - rho
    m = np.clip(m * tau, 0, None)
    return m / m.sum()


def outcome_probs(m: np.ndarray) -> tuple[float, float, float]:
    return float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum())


def _total_dist(m: np.ndarray) -> np.ndarray:
    n = m.shape[0]
    tot = np.zeros(2 * n - 1)
    for i in range(n):
        for j in range(n):
            tot[i + j] += m[i, j]
    return tot


def line_probs(dist: np.ndarray, line: float) -> tuple[float, float, float]:
    """(over, under, push) for a line on a discrete distribution."""
    k = np.arange(len(dist))
    over = float(dist[k > line].sum())
    under = float(dist[k < line].sum())
    push = float(dist[k == line].sum()) if float(line).is_integer() else 0.0
    return over, under, push


def corners_dist(mu: float, size: float = config.CORNERS_DISPERSION, kmax: int = 40) -> np.ndarray:
    p = size / (size + mu)
    d = nbinom.pmf(np.arange(kmax + 1), size, p)
    return d / d.sum()


def _mp(market, sel, p, push=None) -> MarketPrediction:
    p = float(min(max(p, 0.0), 1.0))
    return MarketPrediction(market=market, selection=sel, probability=round(p, 4),
                            fair_odds=round(1 / p, 2) if p > 1e-4 else None,
                            push_probability=None if push is None else round(push, 4))


def predict(f: Features, extra_goal_lines=(), extra_corner_lines=(), rho: float = config.DC_RHO) -> Prediction:
    m = score_matrix(f.lambda_home, f.lambda_away, rho)
    ph, pd, pa = outcome_probs(m)
    base = score_matrix(f.baseline_lambda_home, f.baseline_lambda_away, 0.0)
    bh, bd, ba = outcome_probs(base)
    gap = max(abs(ph - bh), abs(pd - bd), abs(pa - ba))

    mk: list[MarketPrediction] = [
        _mp("1x2", f"Home win ({f.home})", ph), _mp("1x2", "Draw", pd), _mp("1x2", f"Away win ({f.away})", pa),
        _mp("double_chance", f"{f.home} or draw", ph + pd), _mp("double_chance", f"{f.away} or draw", pa + pd),
        _mp("double_chance", f"{f.home} or {f.away}", ph + pa),
    ]
    tot = _total_dist(m)
    for line in sorted(set(STANDARD_GOAL_LINES) | set(extra_goal_lines)):
        o, u, push = line_probs(tot, line)
        mk += [_mp("over_under", f"Over {line} goals", o, push or None),
               _mp("over_under", f"Under {line} goals", u, push or None)]
    p_btts = float(m[1:, 1:].sum())
    mk += [_mp("btts", "BTTS Yes", p_btts), _mp("btts", "BTTS No", 1 - p_btts)]
    hm, am = m.sum(axis=1), m.sum(axis=0)
    for team, d in ((f.home, hm), (f.away, am)):
        o, u, _ = line_probs(d, 1.5)
        mk += [_mp("team_total", f"{team} over 1.5 goals", o), _mp("team_total", f"{team} under 1.5 goals", u)]

    cdist = corners_dist(f.corners_home + f.corners_away)
    exp_corners = f.corners_home + f.corners_away
    for line in sorted(set(STANDARD_CORNER_LINES) | set(extra_corner_lines)):
        o, u, push = line_probs(cdist, line)
        mk += [_mp("corners_over_under", f"Over {line} corners", o, push or None),
               _mp("corners_over_under", f"Under {line} corners", u, push or None)]

    flat = [(f"{i}-{j}", float(m[i, j])) for i in range(m.shape[0]) for j in range(m.shape[1])]
    top = sorted(flat, key=lambda x: -x[1])[:5]
    for s, p in top:
        mk.append(_mp("correct_score", s, p))
    mk.append(MarketPrediction(market="expected", selection=f"Expected corners {exp_corners:.1f}",
                               probability=1.0))
    return Prediction(home=f.home, away=f.away, lambda_home=f.lambda_home, lambda_away=f.lambda_away,
                      p_home=round(ph, 4), p_draw=round(pd, 4), p_away=round(pa, 4),
                      top_scores=[(s, round(p, 4)) for s, p in top], markets=mk, ensemble_gap=round(gap, 4))


def answer_markets(queries: list[MarketQuery], pred: Prediction) -> list[MarketPrediction]:
    """Pick the rows of `pred.markets` that answer what the user asked."""
    out: list[MarketPrediction] = []

    def find(market: str, needle: str = "") -> list[MarketPrediction]:
        return [x for x in pred.markets if x.market == market and needle.lower() in x.selection.lower()]

    for q in queries:
        t = q.market
        if t in (MarketType.result_1x2, MarketType.win):
            rows = find("1x2")
            if q.side and q.side.lower() == "draw":
                rows = find("1x2", "draw")
            elif q.side:
                rows = find("1x2", q.side) or rows
            out += rows
        elif t == MarketType.double_chance:
            out += find("double_chance")
        elif t == MarketType.over_under:
            line = q.line or 2.5
            rows = find("over_under", f"{line} goals")
            out += [r for r in rows if not q.side or r.selection.lower().startswith(q.side)]
        elif t == MarketType.corners_over_under:
            line = q.line or 9.5
            rows = find("corners_over_under", f"{line} corners")
            out += [r for r in rows if not q.side or r.selection.lower().startswith(q.side)]
            out += find("expected", "corners")
        elif t == MarketType.btts:
            out += find("btts")
        elif t == MarketType.correct_score:
            out += find("correct_score")[:3]
        elif t == MarketType.team_total:
            out += find("team_total", q.side or "")
    seen, uniq = set(), []
    for r in out:
        if (r.market, r.selection) not in seen:
            seen.add((r.market, r.selection))
            uniq.append(r)
    return uniq
