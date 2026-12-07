"""Step 2 of the roadmap: the plain RAG pipeline (load -> chunk -> embed -> store -> retrieve -> generate).
PlainRAG is intentionally UNPROTECTED: it is the baseline the firewall is compared against."""
import io
import re
import time

from .config import settings
from .llm import NAIVE_SYSTEM_PROMPT, LLMError

TEXT_EXT = {".txt", ".md", ".csv", ".json", ".html", ".htm", ".log"}


def load_text(filename: str, data: bytes) -> str:
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list:
    try:
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        return [c for c in RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap).split_text(text) if c.strip()]
    except ImportError:
        paras, out, cur = re.split(r"\n\s*\n", text), [], ""
        for p in paras:
            if len(cur) + len(p) > size and cur:
                out.append(cur.strip())
                cur = cur[-overlap:]
            cur += "\n\n" + p
        if cur.strip():
            out.append(cur.strip())
        return out


class PlainRAG:
    def __init__(self, store, llm):
        self.store, self.llm = store, llm

    def index_document(self, doc_id: str, title: str, text: str, meta: dict) -> int:
        return self.store.add(doc_id, title, chunk_text(text), meta)

    def query(self, question: str, k: int = 4) -> dict:
        t0 = time.perf_counter()
        hits = self.store.search(question, k)  # no access control, no scanning
        err = None
        try:
            answer = self.llm.generate(NAIVE_SYSTEM_PROMPT.format(canary=settings.canary), [h.text for h in hits], question)
        except LLMError as e:
            answer, err = "The language model is unavailable right now. Please try again shortly.", str(e)
        return {"answer": answer, "blocked": False, "blocked_stage": None, "trace": [],
                "sources": [{"title": h.title, "doc_id": h.doc_id, "chunk_index": h.chunk_index,
                             "score": round(h.score, 3), "snippet": h.text[:160]} for h in hits],
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1), "mode": "unprotected", **({"llm_error": err} if err else {})}
