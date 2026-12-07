"""Embedding backends. SentenceTransformers when available, otherwise a deterministic
feature-hashing embedder so the project still runs offline / in CI."""
import re
import zlib

import numpy as np

from .config import settings

_STOP = set("a an the of to in on for and or is are was were be by with at as it this that from your you my our what how do does can i me".split())


def _stem(t: str) -> str:
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and len(t) > 3:
        return t[:-1]
    return t


class HashEmbedder:
    name = "hash"
    model_name = "feature-hashing"
    dim = 384

    def embed_query(self, text):
        return self.embed([text])[0]

    def embed(self, texts):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = [_stem(x) for x in re.findall(r"[a-z0-9]+", t.lower()) if x not in _STOP]
            feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = zlib.crc32(f.encode())
                out[i, h % self.dim] += (1.0 if "_" not in f else 0.5) * (1 if (h >> 16) & 1 else -1)
            n = np.linalg.norm(out[i])
            if n:
                out[i] /= n
        return out


class SBERTEmbedder:
    name = "sbert"

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=settings.sbert_device or None)
        self.dim = self.model.get_sentence_embedding_dimension()

    def _encode(self, texts, prefix=""):
        texts = [prefix + t for t in texts] if prefix else list(texts)
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, batch_size=32, show_progress_bar=False),
                          dtype=np.float32)

    def embed(self, texts):
        """Documents / symmetric comparisons (the optional SBERT_DOC_PREFIX is applied)."""
        return self._encode(texts, settings.sbert_doc_prefix)

    def embed_query(self, text):
        """Search queries: asymmetric models (e5, bge) need SBERT_QUERY_PREFIX here."""
        return self._encode([text], settings.sbert_query_prefix)[0]


_embedder = None


def get_embedder():
    global _embedder
    if _embedder is None:
        if settings.embedding_backend in ("auto", "sbert"):
            try:
                _embedder = SBERTEmbedder(settings.sbert_model)
            except Exception as e:  # missing package / offline / model not downloadable
                if settings.embedding_backend == "sbert":
                    raise
                print(f"[secureai] WARNING: SentenceTransformers unavailable ({type(e).__name__}: {e}); falling back to the "
                      "hash embedder. Retrieval and the semantic injection check are much weaker. Set EMBEDDING_BACKEND=sbert to fail instead.")
        if _embedder is None:
            _embedder = HashEmbedder()
    return _embedder
