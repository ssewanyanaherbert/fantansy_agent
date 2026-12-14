"""FastAPI entrypoint.

  POST /chat          JSON: {"message": "...", "attachments": [{"filename", "content_type", "data_b64"}]}
  POST /chat/upload   multipart form: message=<text>, files=<images / csv / json / txt / pdf> (repeatable)
  POST /fantasy       {"gameweek": 8, "budget": 100}
  POST /rag/docs      add team news / injury notes to the knowledge base
  GET  /health        liveness + which models / sources are reachable
  GET  /metrics       Prometheus

Accepted attachments
  images  : betslip or odds screenshots, fixture lists, FPL team screenshots, team-news graphics
  tables  : CSV / JSON match results (used as an extra data source) or odds rows (value check)
  text    : TXT / MD / PDF articles and injury reports (added to the RAG knowledge base)
"""
from __future__ import annotations

import base64
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from app import config
from app.fantasy.fpl import load_gameweek
from app.jobs.grade_predictions import log_prediction
from app.llm.client import ModelRouter
from app.perception.files import MAX_FILE_BYTES, MAX_FILES
from app.pipeline.cache_router import CacheRouter
from app.pipeline.data_agent import DataAgent
from app.pipeline.orchestrator import Orchestrator
from app.rag.store import Doc, make_rag
from app.schemas import Attachment, ChatRequest, ChatResponse
from app.sources.api_football import APIFootballSource
from app.sources.history import DBSource, PostgresHistory
from app.sources.scraper_client import ScraperSource

STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    api = APIFootballSource()
    router = ModelRouter()
    cache = CacheRouter()
    STATE["router"] = router
    STATE["rag"] = make_rag()
    STATE["orch"] = Orchestrator(
        router=router,
        data_agent=DataAgent([api, ScraperSource(), DBSource(PostgresHistory())]),
        cache=cache,
        rag=STATE["rag"],
        fantasy_loader=load_gameweek,
        fixture_lookup=api.find_fixture if api.enabled else None,
    )
    yield
    await router.aclose()


app = FastAPI(title="Football Prediction Agent", version="0.2.0", lifespan=lifespan)


async def _run(message: str, attachments: list[Attachment], background: BackgroundTasks) -> ChatResponse:
    if not message.strip() and not attachments:
        raise HTTPException(400, "send a message, an attachment, or both")
    resp = await STATE["orch"].handle(message, attachments or None)
    background.add_task(log_prediction, resp)          # graded later by app.jobs.grade_predictions
    return resp


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, background: BackgroundTasks):
    return await _run(req.message, req.attachments, background)


@app.post("/chat/upload", response_model=ChatResponse)
async def chat_upload(background: BackgroundTasks, message: str = Form(""),
                      files: list[UploadFile] = File(default=[])):
    if len(files) > MAX_FILES:
        raise HTTPException(413, f"at most {MAX_FILES} files per message")
    atts = []
    for f in files:
        raw = await f.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise HTTPException(413, f"{f.filename} is larger than {MAX_FILE_BYTES // 2**20} MB")
        atts.append(Attachment(filename=f.filename or "file", content_type=f.content_type or "",
                               data_b64=base64.b64encode(raw).decode()))
    return await _run(message, atts, background)


class FantasyRequest(BaseModel):
    gameweek: int | None = None
    budget: float | None = None


@app.post("/fantasy", response_model=ChatResponse)
async def fantasy(req: FantasyRequest):
    q = f"fantasy team gameweek {req.gameweek or ''} {req.budget or config.FPL_BUDGET}m"
    return await STATE["orch"].handle(q)


@app.post("/rag/docs")
async def add_docs(docs: list[Doc]):
    await STATE["rag"].add(docs)
    return {"added": len(docs)}


@app.get("/health")
async def health():
    r: ModelRouter = STATE["router"]
    return {"ok": True, "llm_mode": r.mode,
            "roles": {role: r.candidates(role) for role in r.roles},
            "vision_models": r.candidates("vision", needs="image"),
            "scraper_enabled": config.SCRAPER_ENABLED, "api_football": bool(config.API_FOOTBALL_KEY)}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)
