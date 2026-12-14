"""RISK / CONFIDENCE — how much the user should trust this specific answer.

Two separate things decide the score:
  1. Data reliability  — sample size, head-to-head, staleness, warnings,
     model disagreement, extra loop passes, number of sources.
  2. Outcome clarity   — how decisive the answered markets are. A 43% favourite
     in 1X2 or a 55/45 over/under is close to a coin flip, so the score is
     CAPPED no matter how good the data is. Without this cap, perfect data on
     an even match was labelled "high", which invites over-staking.

Confidence is capped at 90: football has irreducible randomness, and an agent
that says "95% sure" teaches users to over-stake."""
from __future__ import annotations

from app.schemas import Features, MarketPrediction, Prediction, RiskAssessment, ValidationReport

CAP = 90

# (threshold on the most likely selection, cap applied when below it)
# 3-way market (home / draw / away)
THREE_WAY_CAPS = [(0.40, 45), (0.45, 55), (0.50, 70)]
# 2-way markets (over/under, BTTS, team totals, corners)
TWO_WAY_CAPS = [(0.55, 50), (0.60, 60), (0.65, 75)]
TWO_WAY_MARKETS = {"over_under", "btts", "team_total", "corners_over_under"}
# double chance is always "likely" and correct score always "unlikely" by design,
# so neither says anything about how clear the outcome is
SKIP_MARKETS = {"expected", "double_chance", "correct_score"}


def _clarity_cap(p: Prediction, answered: list[MarketPrediction]) -> tuple[int, str | None]:
    """Lowest cap across the markets the user asked about, plus the reason."""
    asked = {m.market for m in answered if m.market not in SKIP_MARKETS}
    cap, reason = CAP, None

    if "1x2" in asked:
        top = max(p.p_home, p.p_draw, p.p_away)
        for limit, c in THREE_WAY_CAPS:
            if top < limit and c < cap:
                cap = c
                reason = f"no outcome is clearly favoured (most likely result only {top:.0%})"
                break

    for market in asked & TWO_WAY_MARKETS:
        top = max(m.probability for m in answered if m.market == market)
        for limit, c in TWO_WAY_CAPS:
            if top < limit and c < cap:
                cap = c
                reason = f"{market.replace('_', ' ')} is close to a coin flip ({top:.0%})"
                break

    return cap, reason


def assess(f: Features, p: Prediction, rep: ValidationReport, answered: list[MarketPrediction],
           loop_iterations: int, sources: list[str]) -> RiskAssessment:
    score, drivers = 100.0, []

    # ---------------------------------------------------------- data reliability
    smin = min(f.sample_home, f.sample_away)
    if smin < 5:
        score -= 30; drivers.append(f"very small recent sample ({smin} games)")
    elif smin < 8:
        score -= 15; drivers.append(f"small recent sample ({smin} games)")
    if f.h2h_n == 0:
        score -= 10; drivers.append("no head-to-head history")
    elif f.h2h_n < 3:
        score -= 5; drivers.append(f"only {f.h2h_n} head-to-head meetings")
    stale = [w for w in rep.warnings if "days old" in w]
    if stale:
        score -= 20; drivers.append(stale[0] + " (team may have changed)")
    other = [w for w in rep.warnings if w not in stale]
    if other:
        score -= min(20, 4 * len(other)); drivers.append(other[0])
    if p.ensemble_gap > 0.05:
        score -= p.ensemble_gap * 50; drivers.append("head-to-head and current form disagree")
    if loop_iterations > 1:
        score -= 5 * (loop_iterations - 1); drivers.append("needed extra data/feature passes")
    if len(set(sources)) == 1:
        score -= 5; drivers.append(f"single data source ({sources[0] if sources else 'none'})")

    # ---------------------------------------------------------- outcome clarity
    cap, reason = _clarity_cap(p, answered)
    if reason:
        drivers.insert(0, reason)  # the most important driver goes first (writer quotes drivers[0])

    if not drivers:
        drivers.append("good sample size, consistent form and head-to-head")

    score = int(max(5, min(CAP, cap, score)))
    label = "high" if score >= 65 else "medium" if score >= 40 else "low"
    guidance = {
        "low": "Treat as information only — the data does not support a stake.",
        "medium": "If you bet, keep stakes small and compare the fair odds with the bookmaker's price.",
        "high": "Even strong picks lose often. Flat, small stakes; only bet when the bookmaker's odds beat the fair odds.",
    }[label]
    return RiskAssessment(confidence=score, label=label, drivers=drivers, stake_guidance=guidance)