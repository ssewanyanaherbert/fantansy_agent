"""Central configuration. Every tunable lives in the CONFIG block below.

Values are read from environment variables (docker compose passes them from
.env) with the defaults shown here. Nothing is passed as a CLI argument.
"""
# =============================================================================
# CONFIG
# =============================================================================
import os

ENV = os.getenv

# --- Inference --------------------------------------------------------------
# mock   = no GPU, deterministic stand-in (pipeline + tests run anywhere)
# local  = every model self-hosted behind Dynamo; remote-only models are skipped
# hybrid = models.yaml decides per model (local -> Dynamo, remote -> provider)
# remote = every model via the OpenAI-compatible provider (test before buying GPUs)
LLM_MODE            = ENV("LLM_MODE", "mock")
INFERENCE_BASE_URL  = ENV("INFERENCE_BASE_URL", "http://dynamo-frontend:8000/v1")
REMOTE_BASE_URL     = ENV("REMOTE_BASE_URL", "")       # any OpenAI-compatible provider
REMOTE_API_KEY      = ENV("REMOTE_API_KEY", "")
MODELS_YAML         = ENV("MODELS_YAML", "config/models.yaml")
LLM_TIMEOUT_S       = float(ENV("LLM_TIMEOUT_S", "60"))

# --- Stores -----------------------------------------------------------------
REDIS_URL           = ENV("REDIS_URL", "redis://redis:6379/0")
POSTGRES_DSN        = ENV("POSTGRES_DSN", "postgresql://bet:bet@postgres:5432/betting")
QDRANT_URL          = ENV("QDRANT_URL", "http://qdrant:6333")
QDRANT_COLLECTION   = ENV("QDRANT_COLLECTION", "football_knowledge")
EMBED_MODEL         = ENV("EMBED_MODEL", "BAAI/bge-small-en-v1.5")

# --- Data sources -----------------------------------------------------------
API_FOOTBALL_KEY    = ENV("API_FOOTBALL_KEY", "")       # api-sports.io (licensed data)
API_FOOTBALL_URL    = ENV("API_FOOTBALL_URL", "https://v3.football.api-sports.io")
SCRAPER_ENABLED     = ENV("SCRAPER_ENABLED", "false").lower() == "true"
SCRAPER_MIN_DELAY_S = float(ENV("SCRAPER_MIN_DELAY_S", "4"))
SCRAPER_USER_AGENT  = ENV("SCRAPER_USER_AGENT", "betting-agent-research/0.1 (contact: you@example.com)")
FPL_API_URL         = ENV("FPL_API_URL", "https://fantasy.premierleague.com/api")
SOURCE_TIMEOUT_S    = float(ENV("SOURCE_TIMEOUT_S", "12"))

# --- Cache (application layer; KV-cache routing lives in Dynamo) -------------
CACHE_ENABLED           = ENV("CACHE_ENABLED", "true").lower() == "true"
CACHE_MAX_TTL_S         = int(ENV("CACHE_MAX_TTL_S", str(6 * 3600)))
CACHE_PREKICKOFF_FLUSH_S= int(ENV("CACHE_PREKICKOFF_FLUSH_S", str(75 * 60)))  # lineups land ~T-60
DATA_CACHE_TTL_S        = int(ENV("DATA_CACHE_TTL_S", str(3 * 3600)))
CACHE_VERSION           = ENV("CACHE_VERSION", "v1")     # bump to invalidate everything

# --- Loop engineering -------------------------------------------------------
LOOP_MAX_ITERATIONS = int(ENV("LOOP_MAX_ITERATIONS", "3"))
LOOP_MAX_SECONDS    = float(ENV("LOOP_MAX_SECONDS", "45"))
LOOP_MAX_LLM_CALLS  = int(ENV("LOOP_MAX_LLM_CALLS", "6"))
WRITER_MAX_REWRITES = int(ENV("WRITER_MAX_REWRITES", "2"))
USE_LLM_CRITIC      = ENV("USE_LLM_CRITIC", "true").lower() == "true"

# --- Modelling --------------------------------------------------------------
RECENT_MATCHES      = int(ENV("RECENT_MATCHES", "20"))
MIN_RECENT_MATCHES  = int(ENV("MIN_RECENT_MATCHES", "5"))
H2H_LOOKBACK_YEARS  = int(ENV("H2H_LOOKBACK_YEARS", "6"))
SHRINK_MATCHES      = float(ENV("SHRINK_MATCHES", "12"))   # pseudo-matches at league average (tuned by harness/backtest.py)
FORM_HALF_LIFE_DAYS = float(ENV("FORM_HALF_LIFE_DAYS", "120"))
H2H_PRIOR_MATCHES   = float(ENV("H2H_PRIOR_MATCHES", "8"))   # shrinkage strength for H2H
DC_RHO              = float(ENV("DC_RHO", "-0.06"))          # Dixon-Coles low-score correction
MAX_GOALS           = int(ENV("MAX_GOALS", "10"))
CORNERS_DISPERSION  = float(ENV("CORNERS_DISPERSION", "40.0"))  # NegBin size on TOTAL corners; larger = closer to Poisson (fit with harness/backtest.py)
LEAGUE_AVG_GOALS    = float(ENV("LEAGUE_AVG_GOALS", "1.38"))    # per team per match fallback
LEAGUE_AVG_CORNERS  = float(ENV("LEAGUE_AVG_CORNERS", "5.1"))
HOME_ADVANTAGE      = float(ENV("HOME_ADVANTAGE", "1.12"))

# --- Fantasy (FPL rules) ----------------------------------------------------
FPL_BUDGET          = float(ENV("FPL_BUDGET", "100.0"))
FPL_MAX_PER_CLUB    = int(ENV("FPL_MAX_PER_CLUB", "3"))
FPL_BENCH_WEIGHT    = float(ENV("FPL_BENCH_WEIGHT", "0.1"))

# --- Product / safety -------------------------------------------------------
RESPONSIBLE_GAMBLING_NOTE = ENV(
    "RESPONSIBLE_GAMBLING_NOTE",
    "Predictions are probabilities, not guarantees. Only stake what you can afford to lose. 18+.",
)
# =============================================================================
