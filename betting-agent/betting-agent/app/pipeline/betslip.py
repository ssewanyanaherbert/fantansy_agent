"""BETSLIP analysis — model probability vs bookmaker price for each pick.

  implied probability = 1 / decimal odds        (includes the bookmaker's margin)
  edge                = model_p * odds - 1      (expected return per unit staked)
Accumulators multiply probabilities assuming independence; two picks from the
same match are correlated, so that is flagged rather than silently multiplied.
"""
# =============================================================================
# CONFIG
# =============================================================================
VALUE_EDGE   = 0.05      # >= +5% expected return -> "value"
POOR_EDGE    = -0.05     # <= -5% -> "poor value"
MAX_SELECTIONS = 12
# =============================================================================


from dataclasses import dataclass, field

from app.pipeline.prediction import score_matrix
from app.schemas import MarketType, Prediction, SlipSelection


def selection_probability(pred: Prediction, sel: SlipSelection) -> float | None:
    """Model probability for exactly this pick, or None if the pick is not supported."""
    side = (sel.side or "").lower()
    rows = {m.selection.lower(): m.probability for m in pred.markets}
    if sel.market == MarketType.result_1x2:
        return {"home": pred.p_home, "draw": pred.p_draw, "away": pred.p_away}.get(side)
    if sel.market == MarketType.double_chance:
        return {"home_draw": pred.p_home + pred.p_draw, "away_draw": pred.p_away + pred.p_draw,
                "home_away": pred.p_home + pred.p_away}.get(side)
    if sel.market in (MarketType.over_under, MarketType.corners_over_under) and sel.line is not None:
        unit = "goals" if sel.market == MarketType.over_under else "corners"
        if side in ("over", "under"):
            return rows.get(f"{side} {sel.line} {unit}")
        return None
    if sel.market == MarketType.btts:
        return rows.get("btts yes") if side in ("yes", "") else rows.get("btts no") if side == "no" else None
    if sel.market == MarketType.correct_score and "-" in side:
        h, a = (int(x) for x in side.split("-"))
        m = score_matrix(pred.lambda_home, pred.lambda_away)
        return float(m[h, a]) if h < m.shape[0] and a < m.shape[1] else 0.0
    return None


def describe(sel: SlipSelection) -> str:
    side = sel.side or ""
    label = {
        MarketType.result_1x2: {"home": f"{sel.home} win", "draw": "Draw", "away": f"{sel.away} win"}.get(side, side),
        MarketType.double_chance: {"home_draw": f"{sel.home} or draw", "away_draw": f"{sel.away} or draw",
                                   "home_away": "No draw"}.get(side, side),
        MarketType.over_under: f"{side.title()} {sel.line} goals",
        MarketType.corners_over_under: f"{side.title()} {sel.line} corners",
        MarketType.btts: f"BTTS {side.title() or 'Yes'}",
        MarketType.correct_score: f"Correct score {side}",
    }.get(sel.market, f"{sel.market.value} {side}")
    return f"{sel.home} vs {sel.away} — {label}"


@dataclass
class PickResult:
    selection: SlipSelection
    label: str
    model_p: float | None = None
    implied_p: float | None = None
    edge: float | None = None
    verdict: str = "not analysed"
    confidence: int | None = None
    reason: str = ""


@dataclass
class SlipResult:
    picks: list[PickResult]
    acc_model_p: float | None = None
    acc_odds: float | None = None
    acc_edge: float | None = None
    warnings: list[str] = field(default_factory=list)


def evaluate(pick: PickResult, model_p: float | None, confidence: int | None) -> PickResult:
    pick.model_p, pick.confidence = model_p, confidence
    odds = pick.selection.odds
    if model_p is None:
        pick.verdict, pick.reason = "not analysed", pick.reason or "market not supported yet"
        return pick
    if odds:
        pick.implied_p = 1 / odds
        pick.edge = model_p * odds - 1
        pick.verdict = "value" if pick.edge >= VALUE_EDGE else "poor value" if pick.edge <= POOR_EDGE else "fair price"
    else:
        pick.verdict = "no odds given"
    return pick


def accumulate(picks: list[PickResult]) -> SlipResult:
    res = SlipResult(picks=picks)
    usable = [p for p in picks if p.model_p is not None and p.selection.odds]
    matches = [(p.selection.home, p.selection.away) for p in usable]
    if len(set(matches)) < len(matches):
        res.warnings.append("two picks come from the same match — they are correlated, so the combined "
                            "probability below is only approximate")
    if len(usable) >= 2 and len(usable) == len(picks):
        p, o = 1.0, 1.0
        for x in usable:
            p *= x.model_p
            o *= x.selection.odds
        res.acc_model_p, res.acc_odds, res.acc_edge = p, round(o, 2), p * o - 1
    elif len(picks) >= 2 and len(usable) < len(picks):
        res.warnings.append("some picks could not be analysed, so no accumulator figure is given")
    return res
