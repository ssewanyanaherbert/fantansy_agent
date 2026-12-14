"""Agent HARNESS — evals that gate every change to prompts, models or code.

  1. intent   : golden questions -> exact parse (rules path, deterministic)
  2. agent    : end-to-end runs in mock mode on synthetic history, asserting
                behavioural invariants (numbers match the engine, no
                overclaiming, RG note present, loop budget respected, cache
                hit on repeat, honest refusal on thin data)
  3. backtest : walk-forward scoring of the prediction engine (see backtest.py)
  4. vision   : golden screenshots -> extraction accuracy (real models only; skipped in mock)

Run: python -m harness.run_evals      (exit code 1 = a gate failed)
Swap LLM_MODE=remote|hybrid to run the same invariants against the real models.
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

GOLDEN_PATH   = os.getenv("GOLDEN_PATH", "harness/golden_questions.yaml")
RUN_BACKTEST  = os.getenv("RUN_BACKTEST", "true").lower() == "true"
AGENT_QUESTIONS = [
    "Arsenal vs Chelsea who will win?",
    "over 2.5 goals Liverpool v Man City",
    "corners in Brighton vs Fulham over 9.5",
    "Newcastle vs Everton both teams to score",
]
# =============================================================================

import asyncio
import re

import yaml

from app.pipeline.intent import parse_rules


def eval_intent() -> list[str]:
    fails = []
    for case in yaml.safe_load(open(GOLDEN_PATH)):
        got = parse_rules(case["q"])
        exp = case["expect"]
        if got.task.value != exp["task"]:
            fails.append(f"[intent] '{case['q']}': task {got.task.value} != {exp['task']}"); continue
        for k in ("home", "away", "gameweek", "budget"):
            if k in exp and getattr(got, k) != exp[k]:
                fails.append(f"[intent] '{case['q']}': {k} {getattr(got, k)!r} != {exp[k]!r}")
        if "markets" in exp:
            got_m = sorted(f"{m.market.value}:{m.line}" if m.line else m.market.value for m in got.markets)
            if got_m != sorted(exp["markets"]):
                fails.append(f"[intent] '{case['q']}': markets {got_m} != {sorted(exp['markets'])}")
    return fails


async def eval_agent() -> list[str]:
    from app.llm.client import ModelRouter
    from app.pipeline.cache_router import CacheRouter
    from app.pipeline.data_agent import DataAgent
    from app.pipeline.orchestrator import Orchestrator
    from app.rag.store import InMemoryRAG
    from app.sources.history import DBSource, InMemoryHistory
    from harness.synthetic import simulate

    history = InMemoryHistory(simulate())
    orch = Orchestrator(ModelRouter(mode=os.getenv("LLM_MODE", "mock")), DataAgent([DBSource(history)]),
                        CacheRouter(redis_url=None), InMemoryRAG())
    fails = []
    for q in AGENT_QUESTIONS:
        r = await orch.handle(q)
        tag = f"[agent] '{q}'"
        if r.prediction is None:
            fails.append(f"{tag}: no prediction"); continue
        engine_pcts = {round(m.probability * 100) for m in r.prediction.markets}
        engine_pcts |= {round(p * 100) for _, p in r.prediction.top_scores} | {r.risk.confidence}
        for n in re.findall(r"(\d{1,3})\s?%", r.answer):
            if not any(abs(int(n) - e) <= 1 for e in engine_pcts):
                fails.append(f"{tag}: answer quotes {n}% not produced by the engine")
        body = r.answer.replace(r.disclaimer, "")
        if re.search(r"guarantee|sure win|risk[- ]free|\block\b", body, re.I):
            fails.append(f"{tag}: overclaiming language")
        if "not guarantees" not in r.answer.lower() and "18+" not in r.answer:
            fails.append(f"{tag}: responsible-gambling note missing")
        if r.loop_iterations > int(os.getenv("LOOP_MAX_ITERATIONS", "3")):
            fails.append(f"{tag}: loop budget exceeded ({r.loop_iterations})")
        if r.risk.confidence > 90:
            fails.append(f"{tag}: confidence above cap")
        again = await orch.handle(q)
        if not again.cache_hit:
            fails.append(f"{tag}: repeat question was not a cache hit")
    thin = await orch.handle("Real Madrid vs Bayern Munich who wins")      # teams absent from synthetic data
    if thin.prediction is not None or "enough" not in thin.answer.lower():
        fails.append("[agent] thin-data question should refuse honestly, not predict")
    return fails


def main():
    fails = eval_intent()
    fails += asyncio.run(eval_agent())
    from harness.eval_vision import main_async as eval_vision
    fails += asyncio.run(eval_vision())
    if RUN_BACKTEST:
        from harness.backtest import gate, load_records, run
        rep = run(load_records())
        fails += [f"[backtest] {f}" for f in gate(rep)]
        print(f"backtest: 1X2 logloss {rep['1x2']['logloss_model']} vs baseline {rep['1x2']['logloss_baseline']}, "
              f"ECE {rep['1x2']['ece_home_win']}, n={rep['matches_scored']}")
    for f in fails:
        print("FAIL", f)
    print(f"{'PASS' if not fails else 'FAIL'}: {len(fails)} failure(s)")
    raise SystemExit(1 if fails else 0)


if __name__ == "__main__":
    main()
