"""CRITIC — decides PASS / FAIL and, on FAIL, *which stage* to loop back to.

Two layers:
  1. deterministic checks (authoritative, free, unit-tested)
  2. LLM review by a different model family than the writer (advisory; it may
     trigger at most one extra loop so a chatty critic cannot spin forever)
Plus the post-writer RESPONSE GUARD, which checks the final text against the
computed numbers (hallucination / overclaiming filter)."""
from __future__ import annotations

import re

from app import config
from app.llm.client import ModelRouter, parse_json
from app.llm.prompts import critic_messages
from app.schemas import CriticVerdict, Features, Prediction, ValidationReport

LAMBDA_RANGE = (0.15, 4.5)
CORNERS_RANGE = (4.0, 17.0)
MAX_ENSEMBLE_GAP = 0.15
BANNED = re.compile(r"\b(guarantee[sd]?|sure win|banker|lock|risk[- ]free|can'?t lose|certain(ly)? (to )?win|100 ?%)\b", re.I)


def deterministic_review(rep: ValidationReport, f: Features | None, p: Prediction | None,
                         iteration: int) -> CriticVerdict:
    if not rep.ok:
        thin = any(e.startswith("thin_history") for e in rep.errors)
        return CriticVerdict(passed=False, reasons=rep.errors, retry_stage="data",
                             hints={"lookback_mult": 2 + iteration if thin else 1, "use_all_sources": True})
    assert f is not None and p is not None
    reasons, hints, stage = [], {}, "none"
    for name, lam in (("home", f.lambda_home), ("away", f.lambda_away)):
        if not (LAMBDA_RANGE[0] <= lam <= LAMBDA_RANGE[1]):
            reasons.append(f"expected goals {name}={lam:.2f} outside plausible range")
            stage, hints["shrink_matches"] = "features", config.SHRINK_MATCHES * 1.5 + 4 * iteration
    tc = f.corners_home + f.corners_away
    if not (CORNERS_RANGE[0] <= tc <= CORNERS_RANGE[1]):
        reasons.append(f"expected total corners {tc:.1f} implausible")
        stage, hints["shrink_matches"] = "features", config.SHRINK_MATCHES * 1.5 + 4 * iteration
    if p.ensemble_gap > MAX_ENSEMBLE_GAP and f.h2h_weight > 0.1:
        reasons.append(f"H2H pulls the 1X2 {p.ensemble_gap:.0%} away from current form — reduce H2H weight")
        stage, hints["h2h_cap"] = "features", max(0.05, f.h2h_weight / 2)
    s = p.p_home + p.p_draw + p.p_away
    if abs(s - 1) > 1e-3 or min(p.p_home, p.p_draw, p.p_away) < 0:
        reasons.append(f"1X2 probabilities sum to {s:.4f}")
        stage = "prediction"
    return CriticVerdict(passed=not reasons, reasons=reasons, retry_stage=stage, hints=hints)


async def llm_review(router: ModelRouter, f: Features, p: Prediction, iteration: int) -> CriticVerdict:
    payload = {"features": f.model_dump(), "probabilities": {"home": p.p_home, "draw": p.p_draw, "away": p.p_away},
               "top_scores": p.top_scores}
    res = await router.chat("critic", critic_messages(payload), json_mode=True)
    data = parse_json(res.text)
    verdict = str(data.get("verdict", "PASS")).upper()
    issues = [str(i) for i in data.get("issues", [])][:4]
    if verdict == "FAIL" and iteration == 0 and data.get("retry_stage") in ("data", "features"):
        stage = data["retry_stage"]
        hints = {"lookback_mult": 2} if stage == "data" else {"shrink_matches": config.SHRINK_MATCHES * 1.5, "h2h_cap": 0.2}
        return CriticVerdict(passed=False, reasons=issues, retry_stage=stage, hints=hints, llm_review=res.model)
    return CriticVerdict(passed=True, reasons=issues, llm_review=res.model)


def response_guard(text: str, allowed_pcts: list[int], must_contain: str) -> list[str]:
    """Problems in the writer's draft. Empty list = safe to send."""
    problems = []
    for num in re.findall(r"(\d{1,3}(?:\.\d+)?)\s?%", text):
        v = float(num)
        if not any(abs(v - a) <= 1 for a in allowed_pcts):
            problems.append(f"quoted {num}% which is not in FACTS (allowed: {sorted(set(allowed_pcts))})")
    body = text.replace(must_contain, "") if must_contain else text      # the RG note itself says "not guarantees"
    hit = BANNED.search(body)
    if hit:
        problems.append(f"overclaiming language: '{hit.group(0)}' — remove it")
    if must_contain and must_contain[:30].lower() not in text.lower():
        problems.append("missing the responsible-gambling note")
    if len(text.split()) > 320:
        problems.append("too long — keep under 220 words")
    return problems


def critic_enabled() -> bool:
    return config.USE_LLM_CRITIC
