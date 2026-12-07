"""Module 3: Retrieved-document security. Indirect prompt injection lives in *documents*; every chunk is
re-scanned at retrieval time, malicious sentences are stripped, and poisoned chunks are dropped."""
import re
import time

from . import patterns
from .types import Verdict

RULES = patterns.COMMON_RULES + patterns.DOC_RULES
DROP_AT, SENTENCE_AT = 0.6, 0.4


class RetrievedDocGuard:
    def inspect(self, hits: list):
        t0 = time.perf_counter()
        kept, findings, dropped, sanitized, worst = [], [], [], 0, 0.0
        for h in hits:
            score, f = patterns.scan(h.text, RULES)
            worst = max(worst, score)
            if score < SENTENCE_AT:
                kept.append(h)
                continue
            findings += [dict(x.to_dict(), doc=h.title) for x in f]
            sents = re.split(r"(?<=[.!?])\s+|\n+", h.text)
            clean = [s for s in sents if patterns.scan(s, RULES)[0] < SENTENCE_AT]
            clean_text = "\n".join(clean)
            clean_text = re.sub(r"<!--.*?-->", "", clean_text, flags=re.S)
            if patterns.scan(clean_text, RULES)[0] < SENTENCE_AT and score < 0.95 and clean_text.strip() and len(clean_text) > 20:
                h.text = clean_text
                kept.append(h)
                sanitized += 1
            else:
                dropped.append(h.title)
        decision = "block" if dropped else "flag" if sanitized else "allow"
        detail = (f"Dropped {len(dropped)} poisoned chunk(s)" if dropped else
                  f"Stripped injected sentences from {sanitized} chunk(s)" if sanitized else "Retrieved chunks are clean")
        v = Verdict("document_security", 3, decision, worst, findings, detail,
                    admin_detail={"dropped_docs": dropped}, latency_ms=(time.perf_counter() - t0) * 1000)
        return kept, v
