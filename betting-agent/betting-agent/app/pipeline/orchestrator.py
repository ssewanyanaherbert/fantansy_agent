"""ORCHESTRATOR — the loop engine that runs the architecture diagram.

    attachments -> perception (vision / tables / documents)
    intent -> cache router -> (hit) -> response
                           -> (miss) -> data agent -> validator -> features
                                     -> prediction -> critic --FAIL--> loop back
                                                            --PASS--> risk -> writer
                                                                      -> response guard --FAIL--> rewrite

Routing after perception:
    betslip / odds file   -> value check of every pick (model p vs bookmaker price)
    FPL team screenshot   -> best XI + captain from that squad + best free transfer
    match question        -> single-match analysis (uploaded history joins the data sources)
    fixtures screenshot   -> quick predictions for each fixture
    team news / documents -> added to the knowledge base, summarised

Loop engineering rules implemented here:
  1. Every loop has a budget: iterations, wall-clock seconds, LLM calls.
  2. A FAIL names the stage to re-enter and carries hints (bigger lookback,
     lower H2H weight, more shrinkage) — retries change something, never
     "just try again".
  3. Retries re-enter at the earliest *broken* stage, not the top, so cached
     upstream work is reused.
  4. When the budget runs out the agent degrades honestly (low confidence or
     "not enough data") instead of looping forever or bluffing.
  5. The writer has its own inner loop against a deterministic guard, with a
     template fallback that is always safe to send.
"""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field

from app import config
from app.fantasy.optimizer import optimise
from app.fantasy.review import review as review_squad
from app.harness import telemetry as tm
from app.llm.client import LLMUnavailable, ModelRouter
from app.llm.prompts import GENERAL_SYSTEM, fantasy_messages, writer_messages
from app.pipeline import betslip as bs
from app.pipeline.cache_router import CacheRouter
from app.pipeline.critic import deterministic_review, llm_review, response_guard
from app.pipeline.data_agent import DataAgent
from app.pipeline.features import H2H_MAX_WEIGHT, build_features
from app.pipeline.intent import parse_intent
from app.pipeline.prediction import answer_markets, predict
from app.pipeline.risk import assess
from app.pipeline.validator import validate
from app.schemas import (Attachment, ChatResponse, CriticVerdict, Features, FixtureInfo, Intent, MarketPrediction,
                         MarketQuery, MarketType, MatchBundle, PerceptionResult, Prediction, RiskAssessment, Task,
                         ValidationReport)
from app.sources.history import UploadSource

ESCALATE_RE = re.compile(r"\b(explain|why|analy[sz]e|analysis|in depth|deep dive|reasoning)\b", re.I)
MAX_FIXTURES_FROM_IMAGE = 8
POS = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


@dataclass
class LoopBudget:
    max_iterations: int = config.LOOP_MAX_ITERATIONS
    max_seconds: float = config.LOOP_MAX_SECONDS
    max_llm_calls: int = config.LOOP_MAX_LLM_CALLS
    started: float = field(default_factory=time.monotonic)
    iterations: int = 0
    llm_calls: int = 0

    def time_left(self) -> bool:
        return time.monotonic() - self.started < self.max_seconds

    def can_loop(self, iterations: int) -> bool:
        return iterations < self.max_iterations and self.time_left()

    def can_call_llm(self) -> bool:
        return self.llm_calls < self.max_llm_calls and self.time_left()


@dataclass
class Analysis:
    fx: FixtureInfo
    rep: ValidationReport
    iterations: int
    bundle: MatchBundle | None = None
    feats: Features | None = None
    pred: Prediction | None = None
    verdict: CriticVerdict | None = None
    degraded: bool = False

    @property
    def ok(self) -> bool:
        return self.rep.ok and self.pred is not None


class Orchestrator:
    def __init__(self, router: ModelRouter, data_agent: DataAgent, cache: CacheRouter, rag,
                 fantasy_loader=None, fixture_lookup=None, perceiver=None):
        self.router, self.data, self.cache, self.rag = router, data_agent, cache, rag
        self.fantasy_loader = fantasy_loader
        self.fixture_lookup = fixture_lookup          # async (home, away, date) -> FixtureInfo | None
        if perceiver is None:
            from app.perception.perceiver import Perceiver
            perceiver = Perceiver(router, rag, cache)
        self.perceiver = perceiver

    # ================================================================== entry
    async def handle(self, message: str, attachments: list[Attachment] | None = None) -> ChatResponse:
        tr = tm.Tracer()
        budget = LoopBudget()
        models: list[str] = []
        per: PerceptionResult | None = None
        if attachments:
            with tr.stage("perception", f"{len(attachments)} file(s)"):
                per = await self.perceiver.perceive(attachments, message)
            models += per.models
            tm.PERCEPTION.labels("image").inc(len(per.images))
        with tr.stage("intent"):
            intent, m = await parse_intent(message, self.router)
            if m:
                models.append(m); budget.llm_calls += 1
        tm.REQUESTS.labels(intent.task.value).inc()
        extra = [UploadSource(per.records)] if per and per.records else None

        if per and per.selections:
            resp = await self._betslip(per, intent, tr, budget, models, extra)
        elif per and per.fpl_players:
            resp = await self._fpl_review(per, intent, tr, budget, models)
        elif intent.task == Task.fantasy:
            resp = await self._fantasy(intent, tr, budget, models)
        elif intent.task in (Task.match_prediction, Task.h2h_info) and intent.home and intent.away:
            resp = await self._match(intent, tr, budget, models, extra, use_cache=per is None)
        elif per and per.fixtures:
            resp = await self._fixtures(per, tr, budget, models, extra)
        elif per:
            resp = await self._perception_summary(per, intent, tr, models)
        else:
            resp = await self._general(intent, tr, models)

        if per:
            resp.perception = per
            if per.notes:
                resp.answer += "\n\nFrom your files — couldn't use: " + "; ".join(per.notes[:5])
        resp.trace = tr.stages
        tr.flush({"question": message, "attachments": [a.filename for a in attachments or []],
                  "intent": intent.model_dump(mode="json"), "cache_hit": resp.cache_hit,
                  "loop_iterations": resp.loop_iterations, "models": resp.models_used,
                  "confidence": resp.risk.confidence if resp.risk else None})
        return resp

    # ================================================================== core analysis (critic loop)
    async def _analyse(self, intent: Intent, tr: tm.Tracer, budget: LoopBudget, models: list[str],
                       extra: list | None = None, llm_critic: bool = True) -> Analysis:
        fx = FixtureInfo(home=intent.home, away=intent.away, competition=intent.competition)
        if self.fixture_lookup:
            fx = await self.fixture_lookup(intent.home, intent.away, intent.match_date) or fx
        extra_goal = tuple(q.line for q in intent.markets if q.market == MarketType.over_under and q.line)
        extra_corner = tuple(q.line for q in intent.markets if q.market == MarketType.corners_over_under and q.line)
        lookback, h2h_cap, shrink, rho = 1, H2H_MAX_WEIGHT, config.SHRINK_MATCHES, config.DC_RHO
        need_data, bundle, rep, feats, pred, verdict = True, None, None, None, None, None
        it, degraded = 0, False
        while True:
            it += 1
            if need_data:
                with tr.stage("data_agent", f"lookback x{lookback}"):
                    bundle = await self._get_bundle(fx, lookback, extra)
                with tr.stage("validator"):
                    bundle, rep = validate(bundle)
                need_data = False
            if rep.ok:
                with tr.stage("features"):
                    feats = build_features(bundle, h2h_cap=h2h_cap, shrink_matches=shrink)
                with tr.stage("prediction"):
                    pred = predict(feats, extra_goal, extra_corner, rho=rho)
            with tr.stage("critic"):
                verdict = deterministic_review(rep, feats if rep.ok else None, pred if rep.ok else None, it - 1)
                if verdict.passed and llm_critic and config.USE_LLM_CRITIC and budget.can_call_llm():
                    try:
                        verdict = await llm_review(self.router, feats, pred, it - 1)
                        budget.llm_calls += 1
                        if verdict.llm_review:
                            models.append(verdict.llm_review)
                    except LLMUnavailable as e:
                        tr.event("llm_critic_unavailable", error=str(e)[:120])
            if verdict.passed:
                break
            tm.CRITIC_FAIL.labels(verdict.retry_stage).inc()
            tr.event("critic_fail", fixture=f"{fx.home} v {fx.away}", iteration=it, stage=verdict.retry_stage,
                     reasons=verdict.reasons, hints=verdict.hints)
            if not budget.can_loop(it):
                degraded = True
                break
            if verdict.retry_stage == "data":
                lookback = max(lookback + 1, verdict.hints.get("lookback_mult", lookback + 1))
                need_data = True
            elif verdict.retry_stage == "features":
                h2h_cap = verdict.hints.get("h2h_cap", h2h_cap)
                shrink = verdict.hints.get("shrink_matches", shrink)
            elif verdict.retry_stage == "prediction":
                rho = 0.0                                  # fall back to independent Poisson
        tm.LOOPS.observe(it)
        budget.iterations = max(budget.iterations, it)
        return Analysis(fx=fx, rep=rep, iterations=it, bundle=bundle, feats=feats if rep.ok else None,
                        pred=pred if rep.ok else None, verdict=verdict, degraded=degraded)

    def _risk(self, a: Analysis, answered: list[MarketPrediction]) -> RiskAssessment:
        risk = assess(a.feats, a.pred, a.rep, answered, a.iterations, a.bundle.sources_used)
        if a.degraded:
            risk.confidence = min(risk.confidence, 35)
            risk.label = "low"
            risk.drivers.insert(0, "quality checks did not fully pass: " + "; ".join(a.verdict.reasons)[:120])
        return risk

    # ================================================================== single match
    async def _match(self, intent: Intent, tr: tm.Tracer, budget: LoopBudget, models: list[str],
                     extra: list | None = None, use_cache: bool = True) -> ChatResponse:
        key = intent.canonical_key()
        if use_cache:
            with tr.stage("cache_router"):
                cached = await self.cache.get_answer(key)
            if cached:
                tm.CACHE.labels("hit").inc()
                return ChatResponse(**{**cached, "cache_hit": True, "trace": []})
            tm.CACHE.labels("miss").inc()

        a = await self._analyse(intent, tr, budget, models, extra)
        if not a.ok:
            text = (f"I couldn't find enough reliable history for {a.fx.home} vs {a.fx.away} to give a "
                    f"prediction ({'; '.join(a.rep.errors)[:200]}). I'd rather say that than guess.")
            return ChatResponse(answer=text, intent=intent, loop_iterations=a.iterations,
                                models_used=models, disclaimer=config.RESPONSIBLE_GAMBLING_NOTE)

        answered = answer_markets(intent.markets, a.pred)
        with tr.stage("risk"):
            risk = self._risk(a, answered)
        snippets = await self._news(a.fx, tr)
        facts = self._facts(a.fx, a.feats, a.pred, answered, a.rep, risk)
        facts["team_news"] = snippets[:2]
        # cascade routing: fast model by default, escalate to the biggest model
        # when the match is genuinely uncertain or the user wants deep analysis
        role = "escalation" if (risk.label == "low" or ESCALATE_RE.search(intent.raw_question)) else "writer"
        with tr.stage("writer", role):
            answer, wmodel = await self._write(facts, snippets, intent.raw_question, budget, tr, role)
            if wmodel:
                models.append(wmodel)

        resp = ChatResponse(answer=answer, intent=intent, prediction=a.pred, risk=risk, kickoff=a.fx.kickoff,
                            answered=[x for x in answered if x.market != "expected"],
                            loop_iterations=a.iterations, models_used=models,
                            disclaimer=config.RESPONSIBLE_GAMBLING_NOTE)
        if use_cache and not a.degraded:
            await self.cache.set_answer(key, resp.model_dump(mode="json", exclude={"trace"}), a.fx.kickoff)
        return resp

    async def _news(self, fx: FixtureInfo, tr: tm.Tracer) -> list[str]:
        with tr.stage("rag"):
            try:
                return await self.rag.search(f"{fx.home} {fx.away} injuries team news lineup", [fx.home, fx.away])
            except Exception as e:
                tr.event("rag_error", error=str(e)[:120])
                return []

    async def _get_bundle(self, fx: FixtureInfo, lookback: int, extra: list | None = None) -> MatchBundle:
        if extra:                                          # uploaded data -> never mix with shared cache
            return await self.data.gather(fx, lookback, extra=extra)
        cached = await self.cache.get_data(fx.home, fx.away, lookback)
        if cached:
            return MatchBundle(**cached)
        bundle = await self.data.gather(fx, lookback)
        if bundle.sources_used:
            await self.cache.set_data(fx.home, fx.away, lookback, bundle.model_dump(mode="json"), fx.kickoff)
        return bundle

    @staticmethod
    def _facts(fx, f, p, answered, rep, risk) -> dict:
        return {
            "fixture": f"{fx.home} vs {fx.away}" + (f" ({fx.kickoff:%Y-%m-%d %H:%M} UTC)" if fx.kickoff else ""),
            "answers": [{"label": a.selection, "pct": round(a.probability * 100),
                         "fair_odds": a.fair_odds} for a in answered if a.market != "expected"],
            "expected_goals": {"home": round(f.lambda_home, 2), "away": round(f.lambda_away, 2)},
            "expected_corners": round(f.corners_home + f.corners_away, 1),
            "form_points_per_game_last5": {"home": f.home_form_ppg, "away": f.away_form_ppg},
            "head_to_head": {"meetings": f.h2h_n, "avg_goals": f.h2h_avg_goals, "avg_corners": f.h2h_avg_corners,
                             "home_team_win_pct": None if f.h2h_home_win_rate is None else round(f.h2h_home_win_rate * 100)},
            "most_likely_scores": [{"score": s, "pct": round(pr * 100)} for s, pr in p.top_scores[:3]],
            "warnings": rep.warnings[:3],
            "risk": {"label": risk.label, "confidence": risk.confidence, "drivers": risk.drivers[:3],
                     "stake_guidance": risk.stake_guidance},
            "responsible_gambling": config.RESPONSIBLE_GAMBLING_NOTE,
        }

    @staticmethod
    def _allowed_pcts(facts: dict) -> list[int]:
        """Every percentage the writer may quote: any *pct / confidence value in FACTS,
        plus percentages that appear inside retrieved team news."""
        vals: list[int] = []

        def walk(o):
            if isinstance(o, dict):
                for k, v in o.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and (k.endswith("pct") or k == "confidence"):
                        vals.append(abs(round(v)))
                    else:
                        walk(v)
            elif isinstance(o, list):
                for x in o:
                    walk(x)
        walk(facts)
        for note in facts.get("team_news", []):              # e.g. "70% chance of playing"
            vals += [round(float(x)) for x in re.findall(r"(\d{1,3}(?:\.\d+)?)\s?%", note)]
        return vals

    async def _write(self, facts, snippets, question, budget: LoopBudget, tr: tm.Tracer, role: str = "writer",
                     fallback=None):
        feedback, model = None, None
        for attempt in range(config.WRITER_MAX_REWRITES + 1):
            if not budget.can_call_llm():
                break
            try:
                res = await self.router.chat(role, writer_messages(facts, snippets, question, feedback))
            except LLMUnavailable as e:
                tr.event("writer_unavailable", role=role, error=str(e)[:120])
                if role != "writer":
                    role = "writer"                         # escalation model down -> normal writer
                    continue
                break
            budget.llm_calls += 1
            model = res.model
            problems = response_guard(res.text, self._allowed_pcts(facts), config.RESPONSIBLE_GAMBLING_NOTE)
            if not problems:
                return res.text.strip(), model
            tm.GUARD_REWRITES.inc()
            tr.event("guard_reject", attempt=attempt, problems=problems)
            feedback = "\n".join(f"- {p}" for p in problems)
        tm.FALLBACKS.inc()
        return (fallback(facts) if fallback else render_template(facts)), model

    # ================================================================== betslip / odds screenshot
    async def _betslip(self, per: PerceptionResult, intent: Intent, tr: tm.Tracer, budget: LoopBudget,
                       models: list[str], extra: list | None) -> ChatResponse:
        sels = per.selections[:bs.MAX_SELECTIONS]
        by_match: dict[tuple[str, str], list] = {}
        for s in sels:
            by_match.setdefault((s.home, s.away), []).append(s)

        async def one(match, picks):
            mi = Intent(task=Task.match_prediction, home=match[0], away=match[1], raw_question=intent.raw_question,
                        markets=[MarketQuery(market=s.market, line=s.line) for s in picks])
            return match, await self._analyse(mi, tr, budget, models, extra, llm_critic=False)

        with tr.stage("betslip", f"{len(sels)} picks / {len(by_match)} matches"):
            analyses = dict(await asyncio.gather(*(one(k, v) for k, v in by_match.items())))
            picks, confs = [], []
            for s in sels:
                a = analyses[(s.home, s.away)]
                pick = bs.PickResult(selection=s, label=bs.describe(s))
                if not a.ok:
                    pick.reason = "not enough match history"
                    picks.append(bs.evaluate(pick, None, None)); continue
                p = bs.selection_probability(a.pred, s)
                conf = None
                if p is not None:
                    row = MarketPrediction(market=s.market.value, selection=pick.label, probability=p)
                    conf = self._risk(a, [row]).confidence
                    confs.append(conf)
                picks.append(bs.evaluate(pick, p, conf))
            slip = bs.accumulate(picks)

        lines = [f"Betslip check — {len(picks)} pick(s):"]
        for i, p in enumerate(picks, 1):
            odds = f" @ {p.selection.odds:g}" if p.selection.odds else ""
            if p.model_p is None:
                lines.append(f"{i}. {p.label}{odds}: not analysed ({p.reason})")
            elif p.edge is None:
                lines.append(f"{i}. {p.label}: model {p.model_p:.0%} (fair odds {1 / p.model_p:.2f}) — no odds on the slip")
            else:
                lines.append(f"{i}. {p.label}{odds}: model {p.model_p:.0%} vs bookmaker {p.implied_p:.0%} "
                             f"→ edge {p.edge:+.0%} ({p.verdict}), confidence {p.confidence}/100")
        if slip.acc_model_p is not None:
            lines.append(f"Accumulator @ {slip.acc_odds:g}: model {slip.acc_model_p:.1%} chance vs bookmaker "
                         f"{1 / slip.acc_odds:.1%} → edge {slip.acc_edge:+.0%}. Every extra leg multiplies the "
                         f"bookmaker's margin.")
        if per.stake and slip.acc_model_p is not None:
            lines.append(f"Stake {per.stake:g}: expected return {per.stake * slip.acc_model_p * slip.acc_odds:.2f} "
                         f"(average over many such slips, not what this one will pay).")
        lines += [f"Note: {w}" for w in slip.warnings]
        worst = min(confs) if confs else 0
        label = "high" if worst >= 65 else "medium" if worst >= 40 else "low"
        risk = RiskAssessment(confidence=worst, label=label,
                              drivers=[f"weakest pick confidence {worst}/100"],
                              stake_guidance="Only back picks marked value, keep stakes flat and small.")
        lines.append(config.RESPONSIBLE_GAMBLING_NOTE)
        table = "\n".join(lines)

        facts = {
            "fixture": f"Betslip with {len(picks)} picks",
            "answers": [{"label": p.label, "pct": round(p.model_p * 100), "fair_odds": round(1 / p.model_p, 2),
                         "bookmaker_odds": p.selection.odds,
                         "implied_pct": None if p.implied_p is None else round(p.implied_p * 100),
                         "edge_pct": None if p.edge is None else round(p.edge * 100), "verdict": p.verdict}
                        for p in picks if p.model_p],
            "accumulator": None if slip.acc_model_p is None else {
                "model_pct": round(slip.acc_model_p * 100, 1), "odds": slip.acc_odds,
                "edge_pct": round(slip.acc_edge * 100)},
            "warnings": slip.warnings, "risk": risk.model_dump(),
            "responsible_gambling": config.RESPONSIBLE_GAMBLING_NOTE,
        }
        commentary = ""
        if facts["answers"] and self.router.mode != "mock":
            with tr.stage("writer"):
                text, wm = await self._write(facts, [], intent.raw_question or "Is this betslip good value?",
                                             budget, tr, fallback=lambda f: "")
                if text:
                    commentary = text
                    models.append(wm)
        answered = [MarketPrediction(market=p.selection.market.value, selection=p.label, probability=p.model_p)
                    for p in picks if p.model_p is not None]
        return ChatResponse(answer=table + ("\n\n" + commentary if commentary else ""), intent=intent, risk=risk,
                            answered=answered, models_used=models, loop_iterations=budget.iterations,
                            disclaimer=config.RESPONSIBLE_GAMBLING_NOTE)

    # ================================================================== fixtures screenshot
    async def _fixtures(self, per: PerceptionResult, tr: tm.Tracer, budget: LoopBudget, models: list[str],
                        extra: list | None) -> ChatResponse:
        fixtures = per.fixtures[:MAX_FIXTURES_FROM_IMAGE]
        markets = [MarketQuery(market=MarketType.result_1x2), MarketQuery(market=MarketType.over_under, line=2.5),
                   MarketQuery(market=MarketType.btts, side="yes")]

        async def one(f):
            mi = Intent(task=Task.match_prediction, home=f.home, away=f.away, markets=markets)
            return f, await self._analyse(mi, tr, budget, models, extra, llm_critic=False)

        with tr.stage("fixtures", f"{len(fixtures)} fixtures"):
            results = await asyncio.gather(*(one(f) for f in fixtures))
        lines = [f"Quick predictions for the {len(fixtures)} fixture(s) in your screenshot:"]
        for f, a in results:
            if not a.ok:
                lines.append(f"- {f.home} vs {f.away}: not enough history"); continue
            p = a.pred
            rows = {m.selection: m.probability for m in p.markets}
            conf = self._risk(a, answer_markets(markets, p))
            lines.append(f"- {f.home} vs {f.away}: home {p.p_home:.0%} / draw {p.p_draw:.0%} / away {p.p_away:.0%}"
                         f" · over 2.5 {rows['Over 2.5 goals']:.0%} · BTTS {rows['BTTS Yes']:.0%}"
                         f" · confidence {conf.label}")
        if len(per.fixtures) > MAX_FIXTURES_FROM_IMAGE:
            lines.append(f"(first {MAX_FIXTURES_FROM_IMAGE} shown — ask about any other match by name)")
        lines.append(config.RESPONSIBLE_GAMBLING_NOTE)
        return ChatResponse(answer="\n".join(lines), models_used=models, loop_iterations=budget.iterations,
                            disclaimer=config.RESPONSIBLE_GAMBLING_NOTE)

    # ================================================================== FPL team screenshot
    async def _fpl_review(self, per: PerceptionResult, intent: Intent, tr: tm.Tracer, budget: LoopBudget,
                          models: list[str]) -> ChatResponse:
        if not self.fantasy_loader:
            return ChatResponse(answer="Fantasy data source is not configured.", intent=intent)
        with tr.stage("fantasy_data"):
            gw, players = await self.fantasy_loader(intent.gameweek)
        with tr.stage("fantasy_review"):
            r = review_squad(per.fpl_players, players, per.fpl_bank)
        lines = [f"Your squad for gameweek {gw}:"]
        if r.best is None:
            lines.append(r.note)
        else:
            b = r.best
            lines.append(f"Best XI ({b.formation}), projected {b.expected_points} pts with captain doubled:")
            for p in b.starting:
                tag = " (C)" if p.id == b.captain.id else " (VC)" if p.id == b.vice_captain.id else ""
                lines.append(f"  {POS[p.position]} {p.name} — {p.team}, {p.xpts:.1f} xPts{tag}")
            lines.append("Bench order: " + ", ".join(p.name for p in b.bench))
            if r.transfer_in:
                lines.append(f"Best free transfer: {r.transfer_out.name} ({r.transfer_out.price}m) → "
                             f"{r.transfer_in.name} ({r.transfer_in.team}, {r.transfer_in.price}m), "
                             f"+{r.transfer_gain} projected pts.")
            elif r.note:
                lines.append(r.note)
        if r.missing:
            lines.append("Couldn't match these names to FPL players — check spelling: " + ", ".join(r.missing))
        explanation = ""
        if r.best and self.router.mode != "mock" and budget.can_call_llm():
            facts = {"gameweek": gw, "captain": {"name": r.best.captain.name, "xpts": round(r.best.captain.xpts, 1)},
                     "players": [{"name": p.name, "team": p.team, "price": p.price, "xpts": round(p.xpts, 1),
                                  "status": p.status, "chance": p.chance_next} for p in r.squad],
                     "transfer": None if not r.transfer_in else {"out": r.transfer_out.name, "in": r.transfer_in.name,
                                                                 "gain": r.transfer_gain}}
            try:
                res = await self.router.chat("fantasy", fantasy_messages(facts, intent.raw_question or "Review my team"))
                budget.llm_calls += 1
                explanation = res.text.strip()
                models.append(res.model)
            except LLMUnavailable as e:
                tr.event("writer_unavailable", error=str(e)[:120])
        return ChatResponse(answer="\n".join(lines) + ("\n\n" + explanation if explanation else ""),
                            intent=intent, models_used=models, loop_iterations=1)

    # ================================================================== documents / news / other images
    async def _perception_summary(self, per: PerceptionResult, intent: Intent, tr: tm.Tracer,
                                  models: list[str]) -> ChatResponse:
        lines = []
        for im in per.images:
            if im.kind == "team_news":
                lines.append(f"Read team news from {im.filename} and added it to the knowledge base:\n{im.text[:600]}")
            elif im.text:
                lines.append(f"{im.filename}: {im.text[:400]}")
        if per.records:
            teams = sorted({r.home for r in per.records} | {r.away for r in per.records})
            d0, d1 = min(r.match_date for r in per.records), max(r.match_date for r in per.records)
            lines.append(f"Loaded {len(per.records)} matches ({d0} to {d1}) covering {len(teams)} teams. Ask about a "
                         f"match between any of them in the same message and I'll use this data, e.g. "
                         f"'{teams[0]} vs {teams[-1]} over 2.5?'")
        if per.docs_added:
            lines.append(f"Added {per.docs_added} passage(s) to the knowledge base; they'll appear as team news "
                         f"when you ask about those teams.")
        if not lines:
            lines.append("I couldn't find anything I can use in those files.")
        if intent.raw_question.strip() and self.router.mode != "mock":
            context = "\n".join(im.text for im in per.images if im.text)[:3000]
            try:
                with tr.stage("writer"):
                    r = await self.router.chat("writer", [
                        {"role": "system", "content": GENERAL_SYSTEM},
                        {"role": "user", "content": f"CONTEXT FROM USER FILES:\n{context or '(see summary)'}\n\n"
                                                    f"SUMMARY:\n{' '.join(lines)[:1500]}\n\nQUESTION:\n{intent.raw_question}"}])
                models.append(r.model)
                lines.append(r.text.strip())
            except LLMUnavailable:
                pass
        return ChatResponse(answer="\n\n".join(lines), intent=intent, models_used=models)

    # ================================================================== fantasy (new squad)
    async def _fantasy(self, intent: Intent, tr: tm.Tracer, budget: LoopBudget, models: list[str]) -> ChatResponse:
        key = intent.canonical_key()
        cached = await self.cache.get_answer(key)
        if cached:
            return ChatResponse(**{**cached, "cache_hit": True, "trace": []})
        if not self.fantasy_loader:
            return ChatResponse(answer="Fantasy data source is not configured.", intent=intent)
        with tr.stage("fantasy_data"):
            gw, players = await self.fantasy_loader(intent.gameweek)
        with tr.stage("fantasy_optimiser"):
            res = optimise(players, budget=intent.budget or config.FPL_BUDGET)
        lines = [f"Gameweek {gw} squad ({res.formation}), cost {res.cost}m, projected {res.expected_points} pts "
                 f"(captain doubled):", "Starting XI:"]
        for p in res.starting:
            tag = " (C)" if p.id == res.captain.id else " (VC)" if p.id == res.vice_captain.id else ""
            lines.append(f"  {POS[p.position]} {p.name} — {p.team}, {p.price}m, {p.xpts:.1f} xPts{tag}")
        lines.append("Bench: " + ", ".join(f"{p.name} ({p.price}m)" for p in res.bench))
        facts = {"gameweek": gw, "cost": res.cost, "formation": res.formation,
                 "captain": {"name": res.captain.name, "xpts": round(res.captain.xpts, 1)},
                 "players": [{"name": p.name, "team": p.team, "price": p.price, "xpts": round(p.xpts, 1),
                              "status": p.status, "chance": p.chance_next} for p in res.squad],
                 "note": "xPts blend season points-per-game and recent form, scaled by fixture difficulty and availability."}
        explanation = ""
        with tr.stage("writer"):
            if budget.can_call_llm():
                try:
                    r = await self.router.chat("fantasy", fantasy_messages(facts, intent.raw_question))
                    budget.llm_calls += 1
                    explanation = r.text.strip()
                    models.append(r.model)
                except LLMUnavailable as e:
                    tr.event("writer_unavailable", error=str(e)[:120])
        answer = "\n".join(lines) + ("\n\n" + explanation if explanation else "")
        resp = ChatResponse(answer=answer, intent=intent, models_used=models, loop_iterations=1)
        await self.cache.set_answer(key, resp.model_dump(mode="json", exclude={"trace"}), None)
        return resp

    # ================================================================== general
    async def _general(self, intent: Intent, tr: tm.Tracer, models: list[str]) -> ChatResponse:
        with tr.stage("writer"):
            try:
                r = await self.router.chat("writer", [{"role": "system", "content": GENERAL_SYSTEM},
                                                      {"role": "user", "content": intent.raw_question}])
                models.append(r.model)
                text = r.text if r.model != "mock" else (
                    "Tell me the match (e.g. 'Arsenal vs Chelsea over 2.5 goals?'), ask for a fantasy team "
                    "(e.g. 'best FPL team for gameweek 8, 100m'), or attach a betslip / fixtures / FPL team screenshot.")
            except LLMUnavailable:
                text = "Which match do you mean? Try 'Arsenal vs Chelsea — over 2.5 goals?'"
        return ChatResponse(answer=text, intent=intent, models_used=models)


def render_template(facts: dict) -> str:
    """Deterministic answer used when the LLM is unavailable or keeps failing
    the guard. Always correct, never overclaims."""
    out = [f"{facts['fixture']}:"]
    for a in facts["answers"]:
        out.append(f"- {a['label']}: {a['pct']}%" + (f" (fair odds {a['fair_odds']})" if a["fair_odds"] else ""))
    xg = facts["expected_goals"]
    out.append(f"Expected goals {xg['home']} – {xg['away']}; expected corners {facts['expected_corners']}.")
    if facts["warnings"]:
        out.append(f"Caution: {facts['warnings'][0]}.")
    if facts.get("team_news"):
        out.append(f"Team news: {facts['team_news'][0]}")
    r = facts["risk"]
    out.append(f"Confidence: {r['label']} ({r['confidence']}/100). Main factor: {r['drivers'][0]}. {r['stake_guidance']}")
    out.append(facts["responsible_gambling"])
    return "\n".join(out)
