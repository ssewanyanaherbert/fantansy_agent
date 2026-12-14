"""Typed contracts between pipeline stages (harness engineering: every hop is
validated, so a bad stage fails loudly at its boundary instead of silently
poisoning the next one)."""
from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ----------------------------------------------------------------------------- intent
class Task(str, Enum):
    match_prediction = "match_prediction"
    h2h_info = "h2h_info"
    fantasy = "fantasy"
    general = "general"


class MarketType(str, Enum):
    result_1x2 = "1x2"
    double_chance = "double_chance"
    over_under = "over_under"          # total goals
    btts = "btts"
    correct_score = "correct_score"
    team_total = "team_total"
    corners_over_under = "corners_over_under"
    win = "win"                        # "will X win?" -> mapped to 1x2 side


class MarketQuery(BaseModel):
    market: MarketType
    line: float | None = None          # 2.5, 9.5 ...
    side: str | None = None            # over/under, home/draw/away, team name, yes/no


class Intent(BaseModel):
    task: Task
    home: str | None = None
    away: str | None = None
    competition: str | None = None
    match_date: date | None = None
    markets: list[MarketQuery] = Field(default_factory=list)
    gameweek: int | None = None
    budget: float | None = None
    raw_question: str = ""
    parsed_by: Literal["rules", "llm", "rules+llm"] = "rules"

    def canonical_key(self) -> str:
        """Deterministic key used by the cache router. Two questions that mean
        the same thing produce the same key; 'over 2.5' and 'over 3.5' never do
        (which is why we do NOT use embedding-similarity caching here)."""
        mk = sorted(f"{m.market.value}:{m.line}:{(m.side or '').lower()}" for m in self.markets)
        parts = [self.task.value, (self.home or "").lower(), (self.away or "").lower(),
                 str(self.match_date or ""), str(self.gameweek or ""), str(self.budget or ""), "|".join(mk)]
        return "::".join(parts)


# ----------------------------------------------------------------------------- data
class MatchRecord(BaseModel):
    match_date: date
    competition: str | None = None
    home: str
    away: str
    home_goals: int
    away_goals: int
    home_corners: int | None = None
    away_corners: int | None = None
    source: str = "unknown"


class FixtureInfo(BaseModel):
    home: str
    away: str
    kickoff: datetime | None = None
    competition: str | None = None
    venue: str | None = None
    fixture_id: str | None = None


class MatchBundle(BaseModel):
    fixture: FixtureInfo
    h2h: list[MatchRecord] = Field(default_factory=list)
    home_recent: list[MatchRecord] = Field(default_factory=list)
    away_recent: list[MatchRecord] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    source_errors: dict[str, str] = Field(default_factory=dict)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    lookback_multiplier: int = 1        # raised by the loop when history is thin


class ValidationReport(BaseModel):
    ok: bool
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    removed_records: int = 0
    conflicts: int = 0


# ----------------------------------------------------------------------------- features / prediction
class Features(BaseModel):
    home: str
    away: str
    lambda_home: float                 # expected goals
    lambda_away: float
    corners_home: float                # expected corners
    corners_away: float
    home_form_ppg: float
    away_form_ppg: float
    h2h_n: int
    h2h_home_win_rate: float | None = None
    h2h_avg_goals: float | None = None
    h2h_avg_corners: float | None = None
    h2h_weight: float = 0.0
    sample_home: int
    sample_away: int
    baseline_lambda_home: float        # form-only model, used for ensemble disagreement
    baseline_lambda_away: float
    notes: list[str] = Field(default_factory=list)


class MarketPrediction(BaseModel):
    market: str
    selection: str
    probability: float
    fair_odds: float | None = None
    push_probability: float | None = None


class Prediction(BaseModel):
    home: str
    away: str
    lambda_home: float
    lambda_away: float
    p_home: float
    p_draw: float
    p_away: float
    top_scores: list[tuple[str, float]]
    markets: list[MarketPrediction]
    model: str = "dixon-coles+negbin-corners"
    ensemble_gap: float = 0.0          # |DC 1X2 - baseline 1X2| max abs diff


class CriticVerdict(BaseModel):
    passed: bool
    reasons: list[str] = Field(default_factory=list)
    retry_stage: Literal["data", "features", "prediction", "none"] = "none"
    hints: dict = Field(default_factory=dict)
    llm_review: str | None = None


class RiskAssessment(BaseModel):
    confidence: int                    # 0-100
    label: Literal["low", "medium", "high"]
    drivers: list[str]
    stake_guidance: str


# ----------------------------------------------------------------------------- perception (multimodal)
class Attachment(BaseModel):
    filename: str
    content_type: str = ""
    data_b64: str                      # base64 file bytes


class SlipSelection(BaseModel):
    home: str
    away: str
    market: MarketType
    line: float | None = None
    side: str | None = None            # home|draw|away|over|under|yes|no|home_draw|away_draw|home_away|"2-1"
    odds_text: str | None = None       # exactly as printed: 2.10, 11/10, +110, evens
    odds: float | None = None          # decimal, converted in code (never by the model)
    raw_text: str = ""


class SeenFixture(BaseModel):
    home: str
    away: str
    kickoff_text: str | None = None
    competition: str | None = None


class ImageExtraction(BaseModel):
    kind: Literal["betslip", "fixtures", "fpl_team", "team_news", "other"] = "other"
    selections: list[SlipSelection] = Field(default_factory=list)
    fixtures: list[SeenFixture] = Field(default_factory=list)
    fpl_players: list[str] = Field(default_factory=list)
    fpl_bank: float | None = None
    stake: float | None = None
    text: str = ""
    unreadable: list[str] = Field(default_factory=list)
    model: str = ""
    filename: str = ""


class PerceptionResult(BaseModel):
    images: list[ImageExtraction] = Field(default_factory=list)
    records: list[MatchRecord] = Field(default_factory=list)        # uploaded match history
    selections: list[SlipSelection] = Field(default_factory=list)   # from slip images + odds files
    fixtures: list[SeenFixture] = Field(default_factory=list)
    fpl_players: list[str] = Field(default_factory=list)
    fpl_bank: float | None = None
    stake: float | None = None
    docs_added: int = 0
    notes: list[str] = Field(default_factory=list)                  # rejected files, unreadable parts
    models: list[str] = Field(default_factory=list)


# ----------------------------------------------------------------------------- API
class ChatRequest(BaseModel):
    message: str = ""
    session_id: str | None = None
    attachments: list[Attachment] = Field(default_factory=list)


class StageTrace(BaseModel):
    stage: str
    ms: float
    detail: str = ""


class ChatResponse(BaseModel):
    answer: str
    intent: Intent | None = None
    prediction: Prediction | None = None
    answered: list[MarketPrediction] = Field(default_factory=list)
    kickoff: datetime | None = None
    risk: RiskAssessment | None = None
    cache_hit: bool = False
    loop_iterations: int = 0
    trace: list[StageTrace] = Field(default_factory=list)
    models_used: list[str] = Field(default_factory=list)
    disclaimer: str = ""
    perception: PerceptionResult | None = None      # what was read from attachments
