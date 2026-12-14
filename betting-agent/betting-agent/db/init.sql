-- Match history (fed by app/jobs/ingest_history.py)
CREATE TABLE IF NOT EXISTS matches (
    id            BIGSERIAL PRIMARY KEY,
    match_date    DATE        NOT NULL,
    competition   TEXT,
    home          TEXT        NOT NULL,
    away          TEXT        NOT NULL,
    home_goals    SMALLINT    NOT NULL,
    away_goals    SMALLINT    NOT NULL,
    home_corners  SMALLINT,
    away_corners  SMALLINT,
    source        TEXT        NOT NULL DEFAULT 'csv',
    loaded_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (match_date, home, away)
);
CREATE INDEX IF NOT EXISTS ix_matches_home ON matches (home, match_date DESC);
CREATE INDEX IF NOT EXISTS ix_matches_away ON matches (away, match_date DESC);

-- Every prediction the agent shows is logged, then graded after full time.
-- This is the feedback loop that tells you if the model is calibrated in production.
CREATE TABLE IF NOT EXISTS predictions_log (
    id            BIGSERIAL PRIMARY KEY,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    home          TEXT NOT NULL,
    away          TEXT NOT NULL,
    kickoff       TIMESTAMPTZ,
    market        TEXT NOT NULL,
    selection     TEXT NOT NULL,
    probability   NUMERIC(6,4) NOT NULL,
    confidence    SMALLINT,
    models_used   TEXT[],
    outcome       SMALLINT,          -- 1 hit / 0 miss / NULL pending, filled by the grading job
    graded_at     TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS ix_predlog_pending ON predictions_log (kickoff) WHERE outcome IS NULL;
