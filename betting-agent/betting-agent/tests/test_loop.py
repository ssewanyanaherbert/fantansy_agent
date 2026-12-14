"""Loop-engineering tests: the critic loop and the writer/guard loop."""
import asyncio
from datetime import date

from app.llm.client import LLMResult, ModelRouter
from app.pipeline.cache_router import CacheRouter
from app.pipeline.critic import response_guard
from app.pipeline.data_agent import DataAgent
from app.pipeline.orchestrator import Orchestrator
from app.rag.store import InMemoryRAG
from app.sources.history import DBSource, InMemoryHistory
from harness.synthetic import simulate

RG = "Predictions are probabilities, not guarantees. Only stake what you can afford to lose. 18+."


class ScriptedRouter(ModelRouter):
    """Writer replies come from a script; everything else uses the mock."""

    def __init__(self, writer_script):
        super().__init__(mode="mock")
        self.script = list(writer_script)
        self.writer_calls = 0

    async def chat(self, role, messages, json_mode=False):
        if role == "writer" and self.script:
            self.writer_calls += 1
            return LLMResult(self.script.pop(0), "scripted", 0.0)
        return await super().chat(role, messages, json_mode)


class ThinUntilLookback(InMemoryHistory):
    """Pretends only 3 recent matches exist unless the loop asks for a deeper lookback."""

    async def recent(self, team, n, before):
        rows = await super().recent(team, n, before)
        return rows[-3:] if n <= 20 else rows


def make(router, store=None):
    store = store or InMemoryHistory(simulate())
    return Orchestrator(router, DataAgent([DBSource(store)]), CacheRouter(redis_url=None), InMemoryRAG())


def run(coro):
    return asyncio.run(coro)


def test_guard_rejects_invented_numbers_and_overclaiming():
    probs = response_guard(f"Arsenal win is a guaranteed lock at 87%. {RG}", [55, 25, 20], RG)
    assert any("87%" in p for p in probs) and any("overclaiming" in p for p in probs)
    assert response_guard(f"Arsenal 55%, draw 25%. {RG}", [55, 25, 20], RG) == []


def test_writer_loop_rewrites_then_passes():
    good = "PLACEHOLDER"
    router = ScriptedRouter(["Arsenal are a 100% sure win, can't lose!", good])
    orch = make(router)

    async def go():
        # make the second scripted draft valid by building it from the engine's own facts
        resp1 = await make(ModelRouter(mode="mock")).handle("Arsenal vs Chelsea who will win?")
        router.script[1] = resp1.answer                    # a draft that satisfies the guard
        return await orch.handle("Arsenal vs Chelsea who will win?")

    resp = run(go())
    assert router.writer_calls == 2
    assert "100%" not in resp.answer and "can't lose" not in resp.answer


def test_writer_falls_back_to_template_when_model_keeps_failing():
    router = ScriptedRouter(["Guaranteed 99% banker"] * 5)
    resp = run(make(router).handle("Liverpool vs Everton over 2.5"))
    assert "Guaranteed" not in resp.answer and RG in resp.answer
    assert "Over 2.5 goals" in resp.answer


def test_critic_loops_back_to_data_with_bigger_lookback():
    store = ThinUntilLookback(simulate())
    resp = run(make(ModelRouter(mode="mock"), store).handle("Arsenal vs Chelsea who will win?"))
    assert resp.loop_iterations == 2 and resp.prediction is not None
    data_stages = [s for s in resp.trace if s.stage == "data_agent"]
    assert [s.detail for s in data_stages] == ["lookback x1", "lookback x2"]


def test_loop_budget_stops_and_refuses_honestly():
    class AlwaysThin(InMemoryHistory):
        async def recent(self, team, n, before):
            return (await super().recent(team, n, before))[-2:]

    resp = run(make(ModelRouter(mode="mock"), AlwaysThin(simulate())).handle("Arsenal vs Chelsea"))
    assert resp.prediction is None and "enough" in resp.answer.lower()
    assert resp.loop_iterations <= 3


def test_uncertain_or_deep_questions_escalate_to_big_model():
    resp = run(make(ModelRouter(mode="mock")).handle("Explain Arsenal vs Chelsea, who wins?"))
    assert [s.detail for s in resp.trace if s.stage == "writer"] == ["escalation"]


def test_repeat_question_hits_cache():
    orch = make(ModelRouter(mode="mock"))
    run(orch.handle("Newcastle vs Fulham both teams to score"))
    again = run(orch.handle("newcastle v fulham btts"))
    assert again.cache_hit
