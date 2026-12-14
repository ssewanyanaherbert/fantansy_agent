"""OpenAI-compatible LLM client + role-based model router.

Two layers of routing exist in this system — do not confuse them:
  * MODEL routing (here): which model handles a role (writer, critic, ...),
    with fallback and a circuit breaker per model.
  * KV-CACHE routing (NVIDIA Dynamo frontend, --router-mode kv): which GPU
    worker *replica* of that model gets the request, chosen by prefix-cache
    overlap. We help it by keeping prompts prefix-stable (see prompts.py).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

import httpx
import yaml

from app import config


@dataclass
class LLMResult:
    text: str
    model: str
    latency_ms: float
    usage: dict = field(default_factory=dict)


class LLMUnavailable(RuntimeError):
    pass


class ModelRouter:
    BREAKER_COOLDOWN_S = 60.0

    def __init__(self, registry_path: str = config.MODELS_YAML, mode: str = config.LLM_MODE):
        with open(registry_path) as f:
            reg = yaml.safe_load(f)
        self.models: dict = reg["models"]
        self.roles: dict = reg["roles"]
        self.mode = mode
        self._open_until: dict[str, float] = {}
        self._client = httpx.AsyncClient(timeout=config.LLM_TIMEOUT_S)

    # ------------------------------------------------------------------ routing
    def _endpoint(self, model: str) -> tuple[str, dict, str]:
        spec = self.models[model]
        if self.mode == "local" and spec.get("endpoint") == "remote":
            raise LLMUnavailable(f"{model} is remote-only and LLM_MODE=local")
        use_remote = self.mode == "remote" or spec.get("endpoint") == "remote"
        if use_remote:
            if not config.REMOTE_BASE_URL:
                raise LLMUnavailable(f"{model} needs REMOTE_BASE_URL, which is empty")
            return (config.REMOTE_BASE_URL, {"Authorization": f"Bearer {config.REMOTE_API_KEY}"},
                    spec.get("remote_model_id", model))
        return config.INFERENCE_BASE_URL, {}, model     # served-model-name on the Dynamo frontend

    def candidates(self, role: str, needs: str = "text") -> list[str]:
        """Models for a role that are healthy and can read the input modality."""
        now = time.monotonic()
        return [m for m in self.roles[role]["models"]
                if self._open_until.get(m, 0) <= now and needs in self.models[m].get("modalities", ["text"])]

    # ------------------------------------------------------------------ call
    async def chat(self, role: str, messages: list[dict], json_mode: bool = False) -> LLMResult:
        rcfg = self.roles[role]
        if self.mode == "mock":
            return _mock_reply(role, messages)
        needs = "image" if has_images(messages) else "text"
        last_err = None
        if not self.candidates(role, needs):
            raise LLMUnavailable(f"no healthy model for role '{role}' accepts {needs} input")
        for model in self.candidates(role, needs):
            spec = self.models[model]
            try:
                base, headers, wire_name = self._endpoint(model)
            except LLMUnavailable as e:
                last_err = e
                continue
            body = {
                "model": wire_name,
                "messages": messages,
                "max_tokens": rcfg["max_tokens"],
                "temperature": rcfg["temperature"],
                **spec.get("reasoning_params", {}).get(rcfg["effort"], {}),
            }
            if json_mode:
                body["response_format"] = {"type": "json_object"}
            t0 = time.perf_counter()
            try:
                r = await self._client.post(f"{base}/chat/completions", json=body, headers=headers)
                r.raise_for_status()
                data = r.json()
                text = data["choices"][0]["message"].get("content") or ""
                return LLMResult(text=text, model=model, latency_ms=(time.perf_counter() - t0) * 1000,
                                 usage=data.get("usage", {}))
            except Exception as e:                      # trip the breaker, try next model
                self._open_until[model] = time.monotonic() + self.BREAKER_COOLDOWN_S
                last_err = e
        raise LLMUnavailable(f"no model available for role '{role}': {last_err}")

    async def aclose(self):
        await self._client.aclose()


def has_images(messages: list[dict]) -> bool:
    return any(isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
               for m in messages)


def text_of(content) -> str:
    """Plain text of an OpenAI message content (string or list of parts)."""
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if p.get("type") == "text")
    return content or ""


def parse_json(text: str) -> dict:
    """Tolerant JSON extraction (models sometimes wrap JSON in prose / fences /
    a reasoning trace)."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


# --------------------------------------------------------------------------- mock
def _mock_reply(role: str, messages: list[dict]) -> LLMResult:
    """Deterministic stand-in so the whole pipeline runs on a laptop with no GPU.
    The mock writer obeys the same rules as the real one (uses FACTS only)."""
    user = text_of(messages[-1]["content"])
    if role == "vision":                # the mock cannot see; say so instead of inventing a slip
        return LLMResult(json.dumps({"kind": "other", "text": "mock mode cannot read images — set LLM_MODE to "
                                     "remote/hybrid/local with MiniMax-M3 or Kimi K3 available"}), "mock", 0.0)
    if role == "intent":
        return LLMResult("{}", "mock", 0.0)
    if role == "critic":
        return LLMResult('{"verdict":"PASS","issues":[],"retry_stage":"none"}', "mock", 0.0)
    m = re.search(r"FACTS:\n(\{.*?\})\n", user + "\n", flags=re.S)
    facts = json.loads(m.group(1)) if m else {}
    if role == "fantasy":
        cap = facts.get("captain", {})
        return LLMResult(f"Captain {cap.get('name', '?')} ({cap.get('xpts', '?')} expected points). "
                         f"Squad cost {facts.get('cost', '?')}m. {facts.get('note', '')}", "mock", 0.0)
    lines = [f"{facts.get('fixture', 'This match')}:"]
    for mk in facts.get("answers", []):
        lines.append(f"- {mk['label']}: {mk['pct']}% (fair odds {mk['fair_odds']})")
    if facts.get("warnings"):
        lines.append(f"Caution: {facts['warnings'][0]}")
    if facts.get("team_news"):
        lines.append(f"Team news: {facts['team_news'][0]}")
    risk = facts.get("risk", {})
    lines.append(f"Confidence: {risk.get('label', '?')} — {', '.join(risk.get('drivers', [])[:2])}.")
    lines.append(facts.get("responsible_gambling", ""))
    return LLMResult("\n".join(lines), "mock", 0.0)
