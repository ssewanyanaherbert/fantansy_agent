"""PERCEPTION stage — every attachment becomes structured data before the
agent reasons about anything.

  image         -> vision transcription (betslip / fixtures / FPL team / team news)
  csv, json     -> match history (extra data source) or odds/selection rows
  txt, md, pdf  -> chunks in the RAG knowledge base (tagged with the teams they mention)
"""
from __future__ import annotations

import asyncio
from datetime import date

from app.llm.client import LLMUnavailable, ModelRouter
from app.perception.files import MAX_FILES, chunk_text, intake, parse_table
from app.perception.vision import read_image
from app.rag.store import Doc
from app.schemas import Attachment, PerceptionResult
from app.sources.teams import find_teams_in_text


class Perceiver:
    def __init__(self, router: ModelRouter, rag, cache=None):
        self.router, self.rag, self.cache = router, rag, cache

    async def perceive(self, attachments: list[Attachment], question: str) -> PerceptionResult:
        res = PerceptionResult()
        if len(attachments) > MAX_FILES:
            res.notes.append(f"only the first {MAX_FILES} attachments were read")
        items = [intake(a) for a in attachments[:MAX_FILES]]
        for it in items:
            if it.kind == "rejected":
                res.notes.append(f"{it.filename}: {it.error}")

        # images in parallel (each is one vision call)
        images = [it for it in items if it.kind == "image"]
        outs = await asyncio.gather(*(read_image(self.router, it.image_b64, question, it.filename, it.sha256,
                                                 self.cache) for it in images), return_exceptions=True)
        for it, ext in zip(images, outs):
            if isinstance(ext, LLMUnavailable):
                res.notes.append(f"{it.filename}: no vision model is available right now ({ext})"[:200])
                continue
            if isinstance(ext, BaseException):
                res.notes.append(f"{it.filename}: could not be read ({type(ext).__name__})")
                continue
            res.images.append(ext)
            if ext.model and ext.model not in res.models:
                res.models.append(ext.model)
            res.selections += [s for s in ext.selections]
            res.fixtures += ext.fixtures
            res.fpl_players += ext.fpl_players
            res.fpl_bank = ext.fpl_bank if ext.fpl_bank is not None else res.fpl_bank
            res.stake = ext.stake if ext.stake is not None else res.stake
            res.notes += [f"{it.filename}: couldn't read '{u}'" for u in ext.unreadable[:5]]
            if ext.kind == "team_news" and ext.text:
                res.docs_added += await self._add_text(ext.text, f"image:{it.filename}", kind="injury")

        for it in items:
            if it.kind == "table":
                records, selections, notes = parse_table(it.rows or [])
                res.records += records
                res.selections += selections
                res.notes += [f"{it.filename}: {n}" for n in notes]
                if not records and not selections and not it.filename.lower().endswith((".csv", ".tsv", ".json")):
                    res.docs_added += await self._add_text(it.text, it.filename)       # was prose after all
                elif records:
                    res.notes.append(f"{it.filename}: loaded {len(records)} matches as an extra data source")
            elif it.kind == "text" and it.text.strip():
                res.docs_added += await self._add_text(it.text, it.filename)
        return res

    async def _add_text(self, text: str, source: str, kind: str = "note") -> int:
        docs = [Doc(text=c, teams=find_teams_in_text(c), published=date.today(), kind=kind, source=source)
                for c in chunk_text(text)]
        if docs:
            await self.rag.add(docs)
        return len(docs)
