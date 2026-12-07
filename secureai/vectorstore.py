"""Qdrant vector store. Access-control filters are pushed down into the vector query,
so unauthorised chunks are never even returned by the database."""
import uuid
from dataclasses import dataclass, field

from qdrant_client import QdrantClient, models as qm

from .config import settings

_client = None


def get_client() -> QdrantClient:
    global _client
    if _client is None:
        _client = QdrantClient(url=settings.qdrant_url) if settings.qdrant_url else QdrantClient(":memory:")
    return _client


@dataclass
class Hit:
    text: str
    score: float
    doc_id: str
    title: str
    chunk_index: int
    meta: dict = field(default_factory=dict)


def _to_filter(spec):
    if not spec:
        return None
    return qm.Filter(must=[
        qm.FieldCondition(key="classification_level", range=qm.Range(lte=spec["max_level"])),
        qm.FieldCondition(key="allowed_roles", match=qm.MatchAny(any=spec["roles"])),
        qm.FieldCondition(key="department", match=qm.MatchAny(any=spec["departments"])),
    ])


class VectorStore:
    def __init__(self, collection: str, embedder):
        self.collection, self.embedder, self.client = collection, embedder, get_client()
        self.ensure()

    def ensure(self):
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                self.collection,
                vectors_config=qm.VectorParams(size=self.embedder.dim, distance=qm.Distance.COSINE))

    def reset(self):
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.ensure()

    def add(self, doc_id: str, title: str, chunks: list, meta: dict) -> int:
        vecs = self.embedder.embed(chunks)
        pts = [qm.PointStruct(
            id=str(uuid.uuid4()), vector=v.tolist(),
            payload={"text": c, "doc_id": doc_id, "title": title, "chunk_index": i, **meta})
            for i, (c, v) in enumerate(zip(chunks, vecs))]
        if pts:
            self.client.upsert(self.collection, points=pts)
        return len(pts)

    def _qvec(self, query: str) -> list:
        fn = getattr(self.embedder, "embed_query", None)
        return (fn(query) if fn else self.embedder.embed([query])[0]).tolist()

    def search(self, query: str, k: int = 4, access=None) -> list:
        vec = self._qvec(query)
        res = self.client.query_points(self.collection, query=vec, query_filter=_to_filter(access),
                                       limit=k, with_payload=True).points
        hits = []
        for p in res:
            pl = dict(p.payload)
            hits.append(Hit(pl.pop("text"), float(p.score), pl.pop("doc_id"), pl.pop("title"),
                            pl.pop("chunk_index"), pl))
        return hits

    def search_withheld(self, query: str, k: int, access) -> list:
        """Monitoring only. Similarity search over the chunks this user may NOT see, run inside Qdrant
        with the authorised filter negated. Only (score, classification_level) leaves the database:
        no text, title, document id or any other payload field."""
        if not access:
            return []
        vec = self._qvec(query)
        res = self.client.query_points(
            self.collection, query=vec, query_filter=qm.Filter(must_not=[_to_filter(access)]), limit=k,
            with_payload=qm.PayloadSelectorInclude(include=["classification_level"]), with_vectors=False).points
        return [(float(p.score), int(p.payload.get("classification_level", -1))) for p in res]

    def delete_doc(self, doc_id: str):
        self.client.delete(self.collection, points_selector=qm.FilterSelector(filter=qm.Filter(
            must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])))

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count
