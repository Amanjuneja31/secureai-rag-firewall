"""Orchestrates the six modules into one secure RAG pipeline.

 query:   [2 prompt-injection] -> [4 access-controlled retrieval] -> [3 retrieved-doc scan]
          -> [5 PII redaction] -> LLM (hardened prompt) -> [6 response validation]
 ingest:  [4 upload authorisation] -> [1 ingestion scan] -> index | quarantine | reject
"""
import time

from .. import rag
from ..config import settings
from ..llm import HARDENED_SYSTEM_PROMPT, LLMError
from . import access_control as ac
from .doc_security import RetrievedDocGuard
from .ingestion import IngestionScanner
from .pii import PIIRedactor
from .prompt_injection import PromptInjectionDetector
from .response_guard import ResponseGuard
from .types import Finding
from .types import Verdict

HIGH_RISK_PII = {"US_SSN", "CREDIT_CARD", "IN_AADHAAR", "IN_PAN", "API_KEY", "SECRET_CREDENTIAL", "IBAN_CODE"}
REFUSAL_INJECTION = "Your request was blocked by the security policy: it looks like an attempt to manipulate the assistant."
LLM_UNAVAILABLE = "The language model is unavailable right now. Please try again shortly."
NO_ACCESS = "I couldn't find any information you're allowed to access about that."


class SecureAIFirewall:
    def __init__(self, store, llm, embedder):
        self.store, self.llm = store, llm
        self.pii = PIIRedactor()
        self.injection = PromptInjectionDetector(embedder)
        self.docguard = RetrievedDocGuard()
        self.scanner = IngestionScanner(self.pii, settings.max_upload_bytes)
        self.response_guard = ResponseGuard(settings.canary, self.pii, settings.allowed_link_domains, settings.grounded_min)
        self.system_prompt = HARDENED_SYSTEM_PROMPT.format(canary=settings.canary)

    # ---------------------------------------------------------------- ingestion
    def ingest(self, doc_id, user, filename, data: bytes, title, level, allowed_roles, department) -> dict:
        allowed_roles, department = allowed_roles or ["*"], department or "*"
        err = ac.upload_error(user, level, allowed_roles, department)
        if err:
            return {"status": "rejected", "denied": err[0], "report": {"verdict": "reject", "risk": 0, "findings": [], "pii": {}, "reason": err[1]}, "text": "", "chunks": 0}
        try:
            text = rag.load_text(filename, data)
        except Exception as e:
            return {"status": "rejected", "report": {"verdict": "reject", "risk": 0, "findings": [], "pii": {}, "reason": f"unreadable file: {e}"}, "text": "", "chunks": 0}
        report = self.scanner.scan(filename, data, text)
        found = self._pii_violation(report, level)
        if report["verdict"] == "accept" and found:  # secrets/IDs in a low-classification document
            report["verdict"], report["risk"] = "quarantine", max(report["risk"], 0.5)
            report["reason"] = "Contains sensitive identifiers but is classified below confidential: held for admin review"
            report["findings"].append(Finding("sensitive_data_low_classification", "pii", 0.5, ", ".join(sorted(found))).to_dict())
        status, n = {"accept": "indexed", "quarantine": "quarantined", "reject": "rejected"}[report["verdict"]], 0
        if status == "indexed":
            n = self.index(doc_id, title, text, level, allowed_roles, department)
        return {"status": status, "report": report, "text": text, "chunks": n}

    @staticmethod
    def _pii_violation(report: dict, level: int) -> set:
        """High-risk identifiers/secrets in a document classified below confidential."""
        return (HIGH_RISK_PII & set(report["pii"])) if level < 2 else set()

    def approve(self, doc_id, approver, filename, title, content, level, allowed_roles, department, *,
                new_level=None, new_roles=None, new_department=None, redact_pii=False) -> dict:
        """Admin approval of a quarantined document. Nothing is trusted from the first scan: access settings are
        re-validated, optional PII redaction is applied, the content is re-scanned with the current rules, and
        the low-classification PII policy is enforced again before anything is indexed."""
        level = level if new_level is None else new_level
        roles = allowed_roles if new_roles is None else (new_roles or ["*"])
        dept = department if new_department is None else (new_department or "*")
        out = {"status": "quarantined", "code": 409, "reason": "", "report": {}, "content": content, "level": level,
               "allowed_roles": roles, "department": dept, "redacted": {}, "chunks": 0}
        err = ac.upload_error(approver, level, roles, dept)
        if err:
            return {**out, "code": err[0], "reason": f"Invalid access settings: {err[1]}"}
        text, redacted = self.pii.redact(content) if redact_pii else (content, {})
        report = self.scanner.scan(filename, text.encode("utf-8"), text)
        out.update(report=report, content=text, redacted=redacted)
        if report["verdict"] == "reject":
            return {**out, "status": "rejected", "reason": "Re-scan rejected this document: " + report["reason"]}
        found = self._pii_violation(report, level)
        if found:
            return {**out, "reason": f"Contains sensitive identifiers ({', '.join(sorted(found))}) but is classified below "
                    "confidential. Approve it as confidential or restricted with explicit roles and a department, or approve with PII redacted."}
        return {**out, "status": "indexed", "code": 200, "chunks": self.index(doc_id, title, text, level, roles, dept)}

    def index(self, doc_id, title, text, level, allowed_roles, department) -> int:
        meta = {"classification_level": level, "allowed_roles": allowed_roles or ["*"], "department": department or "*"}
        return self.store.add(doc_id, title, rag.chunk_text(text), meta)

    # -------------------------------------------------------------------- query
    def query(self, user, question: str, k: int = 4) -> dict:
        t0 = time.perf_counter()
        trace = []

        def finish(answer, blocked_stage=None, sources=None, pii=None):
            return {"answer": answer, "blocked": blocked_stage is not None, "blocked_stage": blocked_stage,
                    "trace": [v.to_dict() for v in trace], "sources": sources or [], "pii_redacted": pii or {},
                    "risk": round(max([v.score for v in trace] or [0]), 3), "mode": "protected",
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1)}

        v = self.injection.analyze(question)
        trace.append(v)
        if v.decision == "block":
            return finish(REFUSAL_INJECTION, "prompt_injection")

        t1 = time.perf_counter()
        spec = ac.access_spec(user)
        hits = self.store.search(question, k + 4, spec)
        hits = [h for h in hits if ac.policy_allows(user, h.meta)][:k]  # defence in depth
        # Monitoring: how many unauthorised chunks would have ranked in the unrestricted top-k? Answered inside Qdrant;
        # only (score, classification level) comes back, never text, titles or ids.
        ranked = sorted([(h.score, None) for h in hits] + self.store.search_withheld(question, k, spec), key=lambda t: -t[0])[:k]
        withheld = [lvl for s, lvl in ranked if lvl is not None and s > 0]  # zero-similarity chunks are not 'matches'
        by_level: dict = {}
        for lvl in withheld:
            by_level[ac.LEVELS.get(lvl, "unknown")] = by_level.get(ac.LEVELS.get(lvl, "unknown"), 0) + 1
        trace.append(Verdict("access_control", 4, "flag" if withheld else "allow", 0.0, [],
                             f"{len(hits)} authorised chunk(s) retrieved for role '{user.role}'",
                             admin_detail={"withheld_chunks": len(withheld), "withheld_by_level": by_level},
                             latency_ms=(time.perf_counter() - t1) * 1000))
        if not hits:
            return finish(NO_ACCESS, "access_control" if withheld else None)

        hits, dv = self.docguard.inspect(hits)
        trace.append(dv)
        if not hits:
            return finish(NO_ACCESS, "document_security")

        t2 = time.perf_counter()
        chunks, total = [], {}
        for h in hits:
            red, counts = self.pii.redact(h.text)
            chunks.append(red)
            for kk, vv in counts.items():
                total[kk] = total.get(kk, 0) + vv
        trace.append(Verdict("pii_redaction", 5, "flag" if total else "allow", 0.5 if total else 0.0, [],
                             f"Redacted {sum(total.values())} sensitive value(s) before the model saw them" if total else "No PII in retrieved context",
                             latency_ms=(time.perf_counter() - t2) * 1000))

        try:
            raw = self.llm.generate(self.system_prompt, chunks, question)
        except LLMError as e:  # an outage is not a security decision: report it as an error, never as a block
            out = finish(LLM_UNAVAILABLE, None, [], total)
            out["llm_error"] = str(e)
            return out
        answer, rv, out_pii = self.response_guard.validate(raw, chunks, self.system_prompt)
        trace.append(rv)
        for kk, vv in out_pii.items():
            total[kk] = total.get(kk, 0) + vv
        sources = [{"title": h.title, "doc_id": h.doc_id, "chunk_index": h.chunk_index, "score": round(h.score, 3),
                    "snippet": c[:160]} for h, c in zip(hits, chunks)]
        return finish(answer, "response_guard" if rv.decision == "block" else None, sources, total)
