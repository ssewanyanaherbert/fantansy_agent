"""CACHE ROUTER — application-level caching (layer 1 of 2).

Layer 1 (here, Redis):
  * answer cache  — key = canonical intent (task, teams, date, markets+lines).
    Exact-match on the *parsed* intent, deliberately NOT embedding similarity:
    "over 2.5" and "over 3.5" embed almost identically but have different answers.
  * data cache    — raw MatchBundle per fixture, shared by every market question
    about that fixture, so "corners?" after "who wins?" skips all source calls.
  TTLs follow the fixture: entries expire before line-ups land (~T-60 min), and
  get short TTLs close to kick-off.
Layer 2 (NVIDIA Dynamo, --router-mode kv): on a miss, requests are routed to the
GPU worker that already holds the longest matching prompt prefix in KV cache.
"""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

from app import config


class _MemoryBackend:
    def __init__(self):
        self.d: dict[str, tuple[float, str]] = {}

    async def get(self, k):
        v = self.d.get(k)
        if not v or v[0] < time.time():
            return None
        return v[1]

    async def set(self, k, v, ex):
        self.d[k] = (time.time() + ex, v)

    async def delete(self, *ks):
        for k in ks:
            self.d.pop(k, None)


class CacheRouter:
    def __init__(self, redis_url: str | None = config.REDIS_URL, enabled: bool = config.CACHE_ENABLED):
        self.enabled = enabled
        self.backend = _MemoryBackend()
        if redis_url and enabled:
            try:
                import redis.asyncio as redis
                self.backend = redis.from_url(redis_url, decode_responses=True)
            except Exception:
                pass
        self.hits = self.misses = 0

    @staticmethod
    def _k(kind: str, raw: str) -> str:
        return f"bet:{config.CACHE_VERSION}:{kind}:" + hashlib.sha256(raw.encode()).hexdigest()[:32]

    @staticmethod
    def ttl_for(kickoff: datetime | None, now: datetime | None = None) -> int:
        if kickoff is None:
            return 3600
        now = now or datetime.now(timezone.utc)
        if kickoff.tzinfo is None:
            kickoff = kickoff.replace(tzinfo=timezone.utc)
        secs = (kickoff - now).total_seconds()
        if secs <= 0:
            return 120                                   # live / just finished: very short
        until_flush = secs - config.CACHE_PREKICKOFF_FLUSH_S
        if until_flush < 300:
            return 300                                   # inside line-up window: 5 min
        return int(min(config.CACHE_MAX_TTL_S, until_flush))

    async def _get(self, key):
        if not self.enabled:
            return None
        try:
            v = await self.backend.get(key)
        except Exception:
            return None                                  # cache down => behave as miss
        return json.loads(v) if v else None

    async def _set(self, key, value, ttl):
        if not self.enabled:
            return
        try:
            await self.backend.set(key, json.dumps(value, default=str), ex=ttl)
        except Exception:
            pass

    # answers --------------------------------------------------------------
    async def get_answer(self, canonical_key: str):
        v = await self._get(self._k("ans", canonical_key))
        if v is None:
            self.misses += 1
        else:
            self.hits += 1
        return v

    async def set_answer(self, canonical_key: str, payload: dict, kickoff: datetime | None):
        await self._set(self._k("ans", canonical_key), payload, self.ttl_for(kickoff))

    # data -----------------------------------------------------------------
    async def get_data(self, home: str, away: str, mult: int):
        return await self._get(self._k("data", f"{home}|{away}|{mult}"))

    async def set_data(self, home: str, away: str, mult: int, bundle: dict, kickoff: datetime | None):
        await self._set(self._k("data", f"{home}|{away}|{mult}"), bundle,
                        min(config.DATA_CACHE_TTL_S, self.ttl_for(kickoff)))
