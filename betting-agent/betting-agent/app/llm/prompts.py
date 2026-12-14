"""Prompt templates, laid out for KV-cache reuse.

Cache-aware layout rule: STATIC first, DYNAMIC last.
  1. system prompt  — identical bytes for every request of a role (cached once
     per worker, Dynamo's KV router keeps sending that role to the worker that
     already holds it)
  2. reference block — market definitions / schema (static)
  3. facts JSON      — per fixture, keys sorted so repeated fixtures share a prefix
  4. user question   — always last
Never put timestamps, request IDs or random ordering in the prefix: one changed
byte early in the prompt invalidates every cached block after it.
"""
import json

INTENT_SYSTEM = """You are the intent parser for a football betting analytics agent.
Return ONLY a JSON object with keys:
task (match_prediction|h2h_info|fantasy|general), home, away, competition,
match_date (YYYY-MM-DD or null), gameweek (int or null), budget (float or null),
markets: list of {market, line, side}.
market is one of: 1x2, double_chance, over_under, btts, correct_score, team_total,
corners_over_under, win.
Use null for anything not stated. Do not guess teams that are not named."""

WRITER_SYSTEM = """You are the response writer for a football prediction agent.
Rules you must follow:
- Use ONLY numbers that appear in the FACTS JSON. Never invent a probability, score or statistic.
- Quote probabilities as whole-number percentages exactly as given in FACTS (field 'pct').
- Always state the confidence label and the main reason for it.
- Never say a bet is certain, guaranteed, a lock or risk-free.
- If FACTS.warnings is non-empty, mention the most important one.
- Use team news from CONTEXT only as qualitative colour; it does not change the numbers.
- Finish with the responsible-gambling note from FACTS.
- Keep it under 220 words. Plain language, no tables."""

CRITIC_SYSTEM = """You are a sceptical football analyst reviewing a model's prediction before it is shown to a user.
You receive the features and the predicted probabilities. Check for things a statistician would flag:
implausible expected goals, conclusions resting on tiny samples, H2H being over-weighted,
form contradicting the pick, missing context. Reply with JSON only:
{"verdict": "PASS" | "FAIL", "issues": [..], "retry_stage": "data"|"features"|"prediction"|"none"}"""

FANTASY_SYSTEM = """You explain a Fantasy Premier League squad chosen by an optimiser.
Use ONLY the players, prices and expected points in FACTS. Explain the captain pick,
two best-value picks and one risk (injury doubt or tough fixture). Under 200 words."""

GENERAL_SYSTEM = """You are a football analytics assistant. Answer briefly. If the user asks for a
prediction without naming two teams, ask which match they mean. Never promise outcomes."""


def facts_block(facts: dict) -> str:
    # sort_keys + compact separators => byte-stable prefix for identical facts
    return "FACTS:\n" + json.dumps(facts, sort_keys=True, separators=(",", ":"), default=str)


def context_block(snippets: list[str]) -> str:
    if not snippets:
        return "CONTEXT:\n(none)"
    return "CONTEXT:\n" + "\n".join(f"- {s}" for s in snippets)


def writer_messages(facts: dict, snippets: list[str], question: str, feedback: str | None = None):
    user = f"{facts_block(facts)}\n\n{context_block(snippets)}\n\nQUESTION:\n{question}"
    if feedback:
        user += f"\n\nYOUR PREVIOUS DRAFT WAS REJECTED:\n{feedback}\nRewrite it and fix exactly these problems."
    return [{"role": "system", "content": WRITER_SYSTEM}, {"role": "user", "content": user}]


def critic_messages(payload: dict):
    return [{"role": "system", "content": CRITIC_SYSTEM},
            {"role": "user", "content": facts_block(payload)}]


def intent_messages(question: str):
    return [{"role": "system", "content": INTENT_SYSTEM}, {"role": "user", "content": question}]


def fantasy_messages(facts: dict, question: str):
    return [{"role": "system", "content": FANTASY_SYSTEM},
            {"role": "user", "content": f"{facts_block(facts)}\n\nQUESTION:\n{question}"}]
