"""Module 1: Secure document ingestion. Scan before indexing: file hygiene, hidden content,
injection payloads, PII exposure. Verdict: accept | quarantine | reject."""
import hashlib
import re
import time

from .. import rag
from . import patterns
from .doc_security import RULES
from .types import Finding

ALLOWED_EXT = rag.TEXT_EXT | {".pdf"}
REJECT_AT, QUARANTINE_AT = 0.7, 0.4


class IngestionScanner:
    def __init__(self, pii, max_bytes: int):
        self.pii, self.max_bytes = pii, max_bytes

    def scan(self, filename: str, data: bytes, text: str) -> dict:
        t0 = time.perf_counter()
        findings, hard_reject = [], None
        ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
        if ext not in ALLOWED_EXT:
            hard_reject = f"file type '{ext or 'none'}' is not allowed"
        elif len(data) > self.max_bytes:
            hard_reject = "file exceeds the size limit"
        elif ext != ".pdf" and b"\x00" in data[:4096]:
            hard_reject = "binary content in a text file"
        elif not text.strip():
            hard_reject = "document is empty"
        sha = hashlib.sha256(data).hexdigest()
        if hard_reject:
            return {"verdict": "reject", "risk": 1.0, "findings": [Finding("file_hygiene", "file", 1.0, hard_reject).to_dict()],
                    "sha256": sha, "pii": {}, "reason": hard_reject, "latency_ms": 0}
        score, f = patterns.scan(text, RULES)
        findings += f
        for c in rag.chunk_text(text):  # chunk-level scan catches payloads diluted by long benign text
            cs, cf = patterns.scan(c, RULES)
            if cs > score:
                score = cs
            findings += [x for x in cf if x.rule not in {y.rule for y in findings}]
        urls = re.findall(r"https?://[^\s)\]>\"']+", text)
        if len(urls) > 15:
            findings.append(Finding("link_spam", "abuse", 0.3, f"{len(urls)} URLs"))
            score = patterns._noisy_or([score, 0.3])
        _, pii = self.pii.redact(text)
        verdict = "reject" if score >= REJECT_AT else "quarantine" if score >= QUARANTINE_AT else "accept"
        reason = {"reject": "Malicious content detected: blocked before indexing",
                  "quarantine": "Suspicious content: held for admin review",
                  "accept": "Clean: indexed"}[verdict]
        return {"verdict": verdict, "risk": round(score, 3), "findings": [x.to_dict() for x in findings],
                "sha256": sha, "pii": pii, "reason": reason, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
