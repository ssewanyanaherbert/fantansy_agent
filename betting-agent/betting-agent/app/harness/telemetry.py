"""Telemetry for the harness: Prometheus metrics + JSONL traces.

Every request writes one trace line (intent, stages, timings, loop path, models,
critic reasons, guard rewrites). The eval harness replays these lines, and you
can load them into Presto/Hive or Power BI to watch the agent in production.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager

from prometheus_client import Counter, Histogram

from app.schemas import StageTrace

TRACE_FILE = os.getenv("TRACE_FILE", "data/traces.jsonl")

REQUESTS = Counter("agent_requests_total", "Requests by task", ["task"])
CACHE = Counter("agent_cache_total", "Answer cache lookups", ["result"])
LOOPS = Histogram("agent_loop_iterations", "Critic loop iterations per request", buckets=(1, 2, 3, 4, 5))
CRITIC_FAIL = Counter("agent_critic_fail_total", "Critic failures by retry stage", ["stage"])
GUARD_REWRITES = Counter("agent_guard_rewrites_total", "Writer drafts rejected by response guard")
PERCEPTION = Counter("agent_perception_total", "Attachments read, by kind", ["kind"])
FALLBACKS = Counter("agent_template_fallback_total", "Answers served by deterministic template")
STAGE_MS = Histogram("agent_stage_ms", "Stage latency (ms)", ["stage"],
                     buckets=(5, 20, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000))


class Tracer:
    def __init__(self):
        self.stages: list[StageTrace] = []
        self.events: list[dict] = []

    @contextmanager
    def stage(self, name: str, detail: str = ""):
        t0 = time.perf_counter()
        st = StageTrace(stage=name, ms=0.0, detail=detail)
        try:
            yield st
        finally:
            st.ms = round((time.perf_counter() - t0) * 1000, 2)
            STAGE_MS.labels(name).observe(st.ms)
            self.stages.append(st)

    def event(self, kind: str, **data):
        self.events.append({"kind": kind, **data})

    def flush(self, record: dict):
        try:
            os.makedirs(os.path.dirname(TRACE_FILE) or ".", exist_ok=True)
            with open(TRACE_FILE, "a") as f:
                f.write(json.dumps({**record, "stages": [s.model_dump() for s in self.stages],
                                    "events": self.events, "ts": time.time()}, default=str) + "\n")
        except OSError:
            pass
