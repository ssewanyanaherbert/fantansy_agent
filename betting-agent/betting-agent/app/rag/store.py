"""RAG — retrieval of team news, injuries, previews, match reports, FPL notes.

Division of labour (important for a betting product):
  numbers  -> statistics engine (prediction.py)
  words    -> RAG context (injuries, suspensions, manager quotes, rotation)
The writer may *mention* retrieved context but may not change a probability
because of it; if you want injuries to move numbers, add them as a feature and
backtest it first.

Retrieval is filtered by team and recency in Qdrant payload, so a 2-year-old
injury note never surfaces for this weekend's game.
"""
from __future__ import annotations

import re
import uuid
from datetime import date, timedelta

from pydantic import BaseModel, Field

from app import config


class Doc(BaseModel):
    text: str
    teams: list[str] = Field(default_factory=list)
    published: date = Field(default_factory=date.today)
    kind: str = "note"              # injury | preview | report | fantasy | note
    source: str = "manual"


class InMemoryRAG:
    """Keyword-overlap fallback (tests, or when Qdrant is not running)."""

    def __init__(self):
        self.docs: list[Doc] = []

    async def add(self, docs: list[Doc]):
        self.docs.extend(docs)

    async def search(self, query: str, teams: list[str], k: int = 4, max_age_days: int = 21) -> list[str]:
        cutoff = date.today() - timedelta(days=max_age_days)
        q = set(re.findall(r"\w+", query.lower()))
        scored = []
        for d in self.docs:
            if d.published < cutoff or (teams and not set(teams) & set(d.teams)):
                continue
            scored.append((len(q & set(re.findall(r"\w+", d.text.lower()))), d))
        scored.sort(key=lambda x: (-x[0], -x[1].published.toordinal()))
        return [f"[{d.kind}, {d.published}] {d.text}" for _, d in scored[:k]]


class QdrantRAG:
    def __init__(self, url: str = config.QDRANT_URL, collection: str = config.QDRANT_COLLECTION,
                 embed_model: str = config.EMBED_MODEL):
        from fastembed import TextEmbedding
        from qdrant_client import AsyncQdrantClient
        self.client = AsyncQdrantClient(url=url)
        self.collection = collection
        self.embedder = TextEmbedding(embed_model)
        self._ready = False

    async def _ensure(self):
        if self._ready:
            return
        from qdrant_client.models import Distance, PayloadSchemaType, VectorParams
        dim = len(next(iter(self.embedder.embed(["probe"]))))
        if not await self.client.collection_exists(self.collection):
            await self.client.create_collection(self.collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
            await self.client.create_payload_index(self.collection, "teams", PayloadSchemaType.KEYWORD)
            await self.client.create_payload_index(self.collection, "published_ord", PayloadSchemaType.INTEGER)
        self._ready = True

    async def add(self, docs: list[Doc]):
        from qdrant_client.models import PointStruct
        await self._ensure()
        vecs = list(self.embedder.embed([d.text for d in docs]))
        pts = [PointStruct(id=str(uuid.uuid5(uuid.NAMESPACE_URL, d.text)), vector=list(v),
                           payload={**d.model_dump(mode="json"), "published_ord": d.published.toordinal()})
               for d, v in zip(docs, vecs)]
        await self.client.upsert(self.collection, pts)

    async def search(self, query: str, teams: list[str], k: int = 4, max_age_days: int = 21) -> list[str]:
        from qdrant_client.models import FieldCondition, Filter, MatchAny, Range
        await self._ensure()
        vec = list(next(iter(self.embedder.embed([query]))))
        must = [FieldCondition(key="published_ord", range=Range(gte=(date.today() - timedelta(days=max_age_days)).toordinal()))]
        if teams:
            must.append(FieldCondition(key="teams", match=MatchAny(any=teams)))
        res = await self.client.query_points(self.collection, query=vec, query_filter=Filter(must=must), limit=k)
        return [f"[{p.payload['kind']}, {p.payload['published']}] {p.payload['text']}" for p in res.points]


def make_rag():
    try:
        return QdrantRAG()
    except Exception:
        return InMemoryRAG()
