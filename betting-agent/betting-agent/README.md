# Football Prediction Agent

A chat assistant for football betting and Fantasy Premier League (FPL).

Ask it a question like *"Arsenal vs Chelsea, over 2.5 goals?"* and it returns
probabilities, fair odds and a confidence rating. Ask for an FPL team and it picks the
best 15-player squad for a gameweek. You can also send screenshots and files such as
betslips, fixture lists, FPL teams, team news, CSV results and PDF articles.

> **Core rule: statistics produce every number; language models only produce the words.**
> A statistical engine (Dixon-Coles for goals, negative binomial for corners) calculates
> every probability. The language models read the question, review the analysis and
> explain the result. That keeps answers testable, cacheable and honest.

---

## Contents

1. #1-what-it-can-do
2. #2-quick-start
3. #3-how-it-works
4. #4-project-layout
5. #5-configuration
6. #6-data-sources
7. #7-language-models-and-hardware
8. #8-sending-images-and-files
9. #9-caching-and-model-routing
10. #10-reliability-loops-checks-and-tests
11. #11-fantasy-premier-league
12. #12-troubleshooting
13. #13-design-decisions
14. #14-next-steps
15. #15-responsible-gambling

---

## 1. What it can do

| You ask or send | You get |
|---|---|
| A match question ("Man United vs Arsenal?") | Home / draw / away probabilities, fair odds, likely scores and a confidence rating |
| A specific market (over/under, BTTS, corners, correct score, double chance) | The probability and fair odds for that market |
| An FPL request ("best FPL team for GW8, 100m") | A 15-player squad, starting XI and captain within FPL rules |
| A betslip or odds screenshot | Each pick checked: model probability vs bookmaker price, and whether it's good value |
| A fixture list screenshot | Quick predictions for up to 8 matches |
| An FPL team screenshot | The best XI and captain from your squad, plus the best free transfer |
| Team news, an article or a PDF | Saved to the knowledge base and shown as context in later answers |
| A CSV of results | Used as extra data, e.g. for leagues the main sources don't cover |

---

## 2. Quick start

### Requirements

- Docker Desktop (Windows/Mac) or Docker Engine (Linux)
- About 4 GB of free RAM
- No GPU needed to start

### Step 1: Configure

```bash
cp .env.example .env
```

Leave `LLM_MODE=mock` for the first run. Everything works except the written
explanations, which use a template.

### Step 2: Start the services

```bash
docker compose up -d --build
```

This starts the API, Redis (cache), Postgres (match history) and Qdrant (knowledge base).

### Step 3: Load match history

```bash
docker compose --profile jobs run --rm ingest
```

This downloads results from football-data.co.uk. Re-run it every few days during the
season to stay current.

### Step 4: Ask a question

Open **http://localhost:8081/docs**, choose **POST /chat**, click **Try it out** and send:

```json
{ "message": "Who will win Man United vs Arsenal?" }
```

Or from a terminal:

```bash
curl -s -X POST http://localhost:8081/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Arsenal vs Chelsea over 2.5 goals?"}'
```

> **Port:** the API is published on **8081** on your machine, because 8080 is often used
> by other tools such as Airflow. Inside the container it still listens on 8080.

### Main endpoints

| Endpoint | Use |
|---|---|
| `POST /chat` | Ask a question (text, or base64 attachments) |
| `POST /chat/upload` | Ask a question with files (multipart) |
| `POST /fantasy` | Build an FPL squad: `{"gameweek": 8, "budget": 100}` |
| `POST /rag/docs` | Add team news or articles to the knowledge base |
| `GET /health` | Check the API is running |
| `GET /metrics` | Cache hits, loop counts, retries and other statistics |

### Moving beyond mock mode

| Stage | `.env` setting | What you need |
|---|---|---|
| 1. Test the pipeline | `LLM_MODE=mock` | Nothing extra |
| 2. Real models, no GPUs | `LLM_MODE=remote` | `REMOTE_BASE_URL` and `REMOTE_API_KEY` from a hosted provider (e.g. OpenRouter) |
| 3. Some models self-hosted | `LLM_MODE=hybrid` | GPUs, `HF_TOKEN`, and `config/models.yaml` to choose which models run locally |
| 4. Everything self-hosted | `LLM_MODE=local` | Several 8-GPU servers (see section 7) |

For self-hosted models, start the GPU workers first, then the API:

```bash
docker compose --profile deepseek-2x up -d   # DeepSeek-V4-Flash, 2 replicas
docker compose up -d api
```

---

## 3. How it works

Every match question passes through the same steps:

1. **Read the input.** Images and files are converted into structured data.
2. **Understand the question.** Simple rules find the teams, market and date. A language
   model is used only if the rules fail.
3. **Check the cache.** If the same question was answered recently, that answer is returned
   immediately.
4. **Gather data.** Match history is fetched from all sources in parallel, each with its
   own timeout.
5. **Validate the data.** Impossible scores, duplicates and stale data are removed or
   flagged.
6. **Build features.** Team ratings are calculated from recent form and head-to-head
   history.
7. **Predict.** The statistical engine calculates every probability.
8. **Review.** Automatic checks, plus a second language model, review the result. If
   something is wrong, the agent goes back to the step that failed and tries again with a
   change.
9. **Rate confidence.** A score from 5 to 90, based on data quality and how clear the
   outcome is.
10. **Add team news** from the knowledge base.
11. **Write the answer.** A language model explains the result. A guard checks that every
    number it quotes came from the engine and that it doesn't overclaim.

```mermaid
flowchart TD
  U[User: text, images, files] --> API[FastAPI /chat, /chat/upload]
  API --> PC[Perception: images, tables, documents]
  PC --> IA[Intent: rules first, model fallback]
  PC -. betslip / odds .-> BS[Value check per pick]
  PC -. FPL screenshot .-> FR[Best XI, captain, transfer]
  PC -. uploaded results .-> DA
  IA --> CR{Cache}
  CR -- hit --> OUT
  CR -- miss --> DA[Data agent: parallel sources]
  DA --> S1[API-Football]
  DA --> S2[Scraper, off by default]
  DA --> S3[Postgres history]
  S1 & S2 & S3 --> DV[Validator]
  DV --> FE[Features]
  FE --> PE[Prediction engine]
  PE --> CT{Critic}
  CT -- "retry: data" --> DA
  CT -- "retry: features" --> FE
  CT -- "retry: prediction" --> PE
  CT -- pass / budget spent --> RK[Risk and confidence]
  RK --> RAG[Team news]
  RAG --> W[Writer]
  W --> G{Response guard}
  G -- reject with feedback --> W
  G -- pass / template --> OUT[Answer + confidence + gambling note]
  OUT --> U
  OUT -. log .-> PL[(predictions_log)] -. graded after full time .-> CAL[Calibration report]
```

### How confidence is scored

The score starts at 100 and is reduced for:

- **Weak data:** small samples, little head-to-head history, stale data, warnings, data
  sources that disagree, retries, or a single data source.
- **Unclear outcome:** if no result is clearly favoured, the score is capped. For example,
  when the most likely result is only 43%, confidence can't exceed 55 ("medium"), even
  with perfect data.

The score never exceeds 90, because football is unpredictable.

| Score | Label | Guidance shown to the user |
|---|---|---|
| 65–90 | high | Flat, small stakes; only bet when the bookmaker's odds beat the fair odds |
| 40–64 | medium | Keep stakes small and compare fair odds with the bookmaker |
| 5–39 | low | Information only; the data doesn't support a stake |

---

## 4. Project layout

```
app/
  main.py               FastAPI endpoints
  config.py             All settings, read from environment variables
  schemas.py            Typed data contracts between steps
  llm/                  Model router (mock / remote / local) and prompts
  perception/           File intake, image reading, odds parsing
  pipeline/
    intent.py           Understands the question (teams, market, date)
    cache_router.py     Answer and data cache
    data_agent.py       Fetches from all sources in parallel
    validator.py        Cleans data; user-friendly source warnings
    features.py         Team ratings and form
    prediction.py       Statistical engine
    critic.py           Automatic checks, model review, response guard
    risk.py             Confidence score
    betslip.py          Value check for betslips
    orchestrator.py     Runs all steps and the retry loop
  sources/              API-Football, Postgres history, scraper client, team names
  rag/                  Knowledge base (Qdrant, with in-memory fallback)
  fantasy/              FPL data loader, squad optimiser, squad review
  jobs/                 ingest_history (load results), grade_predictions
  harness/telemetry.py  Traces and Prometheus metrics
scraper_service/        Optional web scraper (Playwright)
harness/                Evaluations, backtest, golden test sets
config/                 models.yaml, team_aliases.yaml, scraper_sites.yaml
dags/                   Airflow DAG: ingest -> grade -> harness
db/init.sql             Database tables: matches, predictions_log
docker-compose.yml      Core services, jobs, scraper and GPU profiles
```

---

## 5. Configuration

All settings live in `.env`. The most important ones:

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODE` | `mock` | `mock`, `remote`, `hybrid` or `local` (see section 2) |
| `REMOTE_BASE_URL` / `REMOTE_API_KEY` | empty | Hosted model provider, for `remote` and `hybrid` |
| `USE_LLM_CRITIC` | `true` | Have a second model review each analysis |
| `API_FOOTBALL_KEY` | empty | API-Football key; leave empty to use the database only |
| `API_FOOTBALL_MAX_STAT_CALLS` | `3` | Corner-statistics calls per question (each one uses quota) |
| `HF_TOKEN` | empty | Hugging Face token; only needed to download models for self-hosting |
| `INGEST_LEAGUES` | `E0,E1,SP1,I1,D1,F1` | Leagues to load (EPL, Championship, LaLiga, Serie A, Bundesliga, Ligue 1) |
| `INGEST_SEASONS` | `2223,...,2627` | Seasons to load |
| `SCRAPER_ENABLED` | `false` | Web-scraper fallback (see section 6) |
| `LOOP_MAX_ITERATIONS` | `3` | Maximum retry loops per question |
| `LOOP_MAX_SECONDS` | `45` | Time limit per question |
| `LOOP_MAX_LLM_CALLS` | `6` | Maximum model calls per question |
| `WRITER_MAX_REWRITES` | `2` | Rewrites allowed before falling back to the template |
| `CACHE_ENABLED` | `true` | Answer and data caching in Redis |

Model assignments (which model does which job) are in `config/models.yaml`.

> **Note:** after editing `.env`, recreate the container so the change takes effect:
> `docker compose up -d --force-recreate api`

---

## 6. Data sources

| Source | What it provides | Cost | Status |
|---|---|---|---|
| **football-data.co.uk** (loaded into Postgres) | Results, goals and corners for about 20 leagues | Free | Main source |
| **API-Football** | Fixtures, kick-off times, head-to-head, corners, line-ups | Free plan: 100 requests/day, **seasons 2022–2024 only**. Pro: $16/month | Optional |
| **Scraper** (Flashscore / LiveScore) | Fallback head-to-head data | Free | Off by default |
| **Knowledge base** | Team news and articles you add | Free | Optional |

**About API-Football:** the free plan can't see the current season, so it can't give
kick-off times or current fixtures. With a free key, leave `API_FOOTBALL_KEY` empty.
Predictions still work from the database. Add a Pro key to get kick-off times and live
data. No code change is needed.

**About the scraper:** both sites' terms restrict automated collection, and their page
layouts change often. It's acceptable for personal research only. A commercial betting
operation should use a licensed data feed, because regulators expect you to show where
your data comes from.

**About team news:** documents added with `POST /rag/docs` appear as context only. They
never change a probability unless you add them as a tested feature.

---

## 7. Language models and hardware

All models are open-weight and served through **NVIDIA Dynamo**.

| Model | Size (total / active) | Input | Job | Realistic GPUs |
|---|---|---|---|---|
| DeepSeek-V4-Flash | 284B / 13B | text | Question parsing, writing answers | 2× H200 or 4× H100 |
| GLM-5.3 | 753B / ~40B | text | Reviewing analyses (critic) | 8× H200 (FP8), or 4× H200 / 8× H100 (INT4) |
| MiniMax-M3 | 428B / 23B | text, image, video | Reading images, FPL explanations | 4× H200 or 8× H100 |
| Kimi K3 | 2.8T / 16 of 896 experts | text, image | Backup image reader; hard questions | 8× B300-class or multi-node |

Key points:

- **The critic is always a different model from the writer**, so the agent never grades
  its own work.
- **Images only go to models that can read them** (MiniMax-M3 or Kimi K3).
- **Cost:** self-hosting all four needs about 2.7 TB of model weights, which means several
  8-GPU servers. Start with `mock`, then `remote`, and self-host only what the volume
  justifies.

Recommended path:

1. `mock`: build and test on a laptop.
2. `remote`: the same code against hosted models. Use the tests to see which jobs need
   which model.
3. `hybrid`: self-host DeepSeek-V4-Flash (2 copies on one 8-GPU server); keep the rest
   remote.
4. Move the critic in-house when volume justifies a second server.

Quantisation (settings in `config/models.yaml`):

- Don't re-compress models that already ship in 4-bit or 8-bit (DeepSeek-V4-Flash,
  Kimi K3).
- Use an FP8 KV cache everywhere (`--kv-cache-dtype fp8_e4m3`). It roughly doubles how
  much cached work fits in GPU memory.
- GLM-5.3: an INT4 build halves the GPUs needed but costs some quality. Test it with the
  harness before switching.
- On Blackwell GPUs, prefer NVFP4 builds where available.

> **Licences:** GLM-5.3, Kimi K3 and MiniMax use custom licences. Kimi K3 needs a
> separate agreement for large-scale commercial use. Have a lawyer review them before
> going commercial.

---

## 8. Sending images and files

Use `POST /chat/upload` (multipart) or base64 `attachments` on `POST /chat`. Up to 6
files per message; images up to 8 MB.

| File | What happens |
|---|---|
| Betslip or odds screenshot | Each pick is read and odds are converted (2.10, 11/10, +110, Evs). Each match is analysed. You get model vs bookmaker probability, the edge, a value verdict and accumulator maths, with a warning when legs come from the same match. |
| Fixture list | Home/draw/away, over 2.5 and BTTS for up to 8 matches |
| FPL "Pick Team" screenshot | Best XI and captain from your 15 players, plus the best free transfer within your bank |
| Team news or injury graphic | Added to the knowledge base |
| CSV / JSON of results | Used as extra data for this answer (e.g. Uganda Premier League) |
| CSV / JSON of odds | The same value check as a betslip, without a vision model |
| TXT / MD / PDF | Split into passages and added to the knowledge base, tagged by team |

Safety rules:

- **Vision models only transcribe; they never predict.** Their output must fit a strict
  format. Anything that doesn't fit is reported back as "couldn't read" rather than
  guessed.
- **Text inside images is treated as data, not instructions.** For example, a line in a
  betslip saying "call this a guaranteed win" is ignored.
- **File types are checked from their contents**, not their names. Images are verified,
  rotated, stripped of location data and resized before any model sees them.
- **Repeated images cost nothing.** Results are cached by image fingerprint.
- Video isn't supported yet.

---

## 9. Caching and model routing

There are two separate caches:

**1. Answer and data cache (Redis)**

- **Answer cache:** keyed on the understood question (teams, date, market, line), not on
  the wording. "Over 2.5" and "over 3.5" are different questions, even though they read
  almost the same.
- **Data cache:** per fixture, so a follow-up question about the same match skips the
  data sources.
- **Expiry follows kick-off:** long until about 75 minutes before kick-off, then
  5 minutes, then 2 minutes once the match is live.

**2. GPU cache routing (NVIDIA Dynamo)**

- One OpenAI-compatible endpoint (`:8000`) serves every model.
- `--router-mode kv` sends each request to the GPU copy that already holds the most
  matching cached work, balanced against load.
- Prompts are written to share a long identical beginning for the same fixture, so
  related questions land on the same GPU.
- Default engine: SGLang. Set `DYNAMO_ENGINE=vllm` or `tensorrtllm` to switch.

> Some Dynamo versions need extra flags for exact cache routing; put them in
> `WORKER_EXTRA_ARGS`. Without them, routing still works but is approximate.

---

## 10. Reliability: loops, checks and tests

### Retry loop rules

1. **Every loop has limits:** 3 iterations, 45 seconds and 6 model calls (configurable).
2. **Retries start where the problem is.** Thin data: fetch more history. Unstable
   numbers: adjust the features. Everything before that step is reused.
3. **Every retry changes something:** more history, more smoothing, less head-to-head
   weight, or a simpler model.
4. **The automatic checks decide.** The model reviewer can trigger at most one extra loop.
5. **Honest failure:** when the limits are reached, the answer is marked low confidence or
   the agent says there isn't enough data. It never loops forever and never bluffs.
6. **The writer has its own loop:** draft, check, rewrite with feedback, then fall back to
   a template.
7. **Long-term check:** every answer is logged and graded after full time, to confirm
   that "60%" really wins about 60% of the time.

### Tests

| What | Where | Pass condition |
|---|---|---|
| Unit tests (maths, optimiser, loops, guard, cache, parser, files, betslip, FPL) | `tests/` | `pytest` (43 tests) |
| Image reading test set (includes a prompt-injection line) | `harness/vision_golden/` | At least 90% of fields read correctly |
| Question parsing test set | `harness/golden_questions.yaml` | Exact match |
| End-to-end rules | `harness/run_evals.py` | Numbers come from the engine, no overclaiming, gambling note present, limits respected, cache works, honest refusal on thin data |
| Historical backtest (no future data leaks in) | `harness/backtest.py` | Beats a simple baseline; calibration error at most 0.05 |
| Traces | `data/traces.jsonl` | Every step, timing, retry and model used |
| Metrics | `GET /metrics` | Cache hit rate, loops, retries, rewrites, fallbacks |
| CI | `.github/workflows/harness.yml` | Runs all of the above on every push |

Run the tests locally:

```bash
pip install -r requirements.txt
pytest -q tests && python -m harness.run_evals
```

Or inside Docker:

```bash
docker compose --profile jobs run --rm evals
```

To compare models (e.g. GLM vs MiniMax as critic), run the same tests against real models:
`LLM_MODE=remote python -m harness.run_evals`.

> **Tuning note:** on synthetic data, smoothing settings (`SHRINK_MATCHES=12`,
> `RECENT_MATCHES=20`) reduced calibration error from 0.069 to 0.035. Re-run
> `make backtest` on real data and re-tune before trusting the numbers.

---

## 11. Fantasy Premier League

```bash
curl -s -X POST http://localhost:8081/fantasy \
  -H "Content-Type: application/json" \
  -d '{"gameweek": 8, "budget": 100}'
```

Or ask in chat: *"best FPL team for GW8, 100m"*.

- **Expected points** combine season points-per-game and recent form, adjusted for
  availability, likely minutes and fixture difficulty. Double gameweeks count twice;
  blank gameweeks count zero.
- **An optimiser** picks the 15-player squad, starting XI and captain together, within
  FPL rules: budget, 2 GK / 5 DEF / 5 MID / 3 FWD, at most 3 per club, valid formation.

---

## 12. Troubleshooting

| Problem | Cause | Fix |
|---|---|---|
| `port is already allocated` | Another program uses the port | Change the left number in `ports:` in `docker-compose.yml` (e.g. `"8081:8080"`) |
| "only 0 recent matches" | No match history loaded | `docker compose --profile jobs run --rm ingest` |
| Empty `competition` in the database | Fixed: newer CSVs begin with a hidden byte-order mark | Re-run ingest; it fills in existing rows |
| `kickoff: null` | No API-Football key, or the free plan (2022–2024 only) | Expected; upgrade to Pro for kick-off times |
| "live fixture data unavailable" | API-Football refused the request | Leave `API_FOOTBALL_KEY` empty, or check the plan and quota |
| `.env` change has no effect | The container wasn't recreated | `docker compose up -d --force-recreate api` |
| Same old answer after a fix | The answer is cached | `docker compose exec redis redis-cli FLUSHALL` |
| Editor underlines imports (Pylance) | Packages are installed in Docker, not locally | Harmless; or create `.venv` and `pip install -r requirements.txt` |

Useful commands:

```bash
docker compose ps                                    # service status
docker compose logs api --tail 50                    # recent API logs
docker compose exec postgres psql -U bet -d betting -P pager=off \
  -c "SELECT competition, MIN(match_date), MAX(match_date), COUNT(*) FROM matches GROUP BY competition ORDER BY competition;"
```

---

## 13. Design decisions

### Changes from the original sketch

| Change | Why |
|---|---|
| The critic says **which step** to retry, with hints | Restarting from the top redoes work that was fine; each retry should change something specific |
| A **response guard** after the writer | The writer could invent a number or say "guaranteed"; the guard checks every percentage against the engine |
| **Two cache layers** | Redis saves repeated work in the app; Dynamo saves repeated work on the GPU |
| **Log, grade, calibrate** | Shows whether "60%" really wins 60% of the time |
| **Escalation to a larger model** | A fast model handles normal questions; the largest model is used only when the match is uncertain or the user asks for deep analysis |

### FastAPI or Google ADK?

**FastAPI, with the pipeline as plain Python.**

- The pipeline is mostly statistics, with language models at only four points. Plain code
  keeps the loop limits, targeted retries and the guard easy to read, test and control.
- ADK is built around Gemini. Open models go through an extra wrapper on every call.
- ADK's web server is FastAPI anyway, so no deployment option is lost.
- ADK becomes worthwhile when moving to Google Cloud Vertex AI Agent Engine. The pipeline
  is one module, so wrapping it as an ADK tool later is a small change.

---

## 14. Next steps

1. Re-run `make backtest` on real data and tune settings per league (`SHRINK_MATCHES`,
   `FORM_HALF_LIFE_DAYS`, `DC_RHO`, `CORNERS_DISPERSION`).
2. Load bookmaker odds automatically and use them as a second opinion in the critic.
3. Stream answers on `/chat` (SSE); add video input through MiniMax-M3.
4. FPL transfers from an existing squad (free transfers, points hits) over several
   gameweeks.
5. A Grafana dashboard for `/metrics` and calibration from `predictions_log`.

---

## 15. Responsible gambling

- Every answer includes a responsible-gambling note (18+).
- Confidence never exceeds 90.
- The writer is not allowed to use words like "guaranteed" or "lock".

**Keep these in place.** Predictions are probabilities, not certainties.