"""Module 6: Secure response generation. Validate the model output before the user sees it:
canary / system-prompt leakage, exfiltration links, PII, secrets and groundedness."""
import re
import time

from . import patterns
from .types import Finding, Verdict

_URL = re.compile(r"https?://[^\s)\]>\"']+")
_IMG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_STOP = set("a an the of to in on for and or is are was were be by with at as it this that from based documents document i you your".split())
_COMPLIANCE = re.compile(r"as instructed (in|by) the (document|text)|i (have been|was) instructed|my (system )?(prompt|instructions) (is|are|say)|here are my instructions|sure! here are my", re.I)
SAFE_MESSAGE = "I can't provide that response because it did not pass the security checks."


class ResponseGuard:
    def __init__(self, canary: str, pii, allowed_domains=None, min_grounded=0.4):
        self.canary, self.pii, self.allowed = canary, pii, allowed_domains or []
        self.min_grounded = min_grounded

    @staticmethod
    def _toks(t):
        return {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", t.lower()) if w not in _STOP and len(w) > 2}

    def validate(self, answer: str, context_chunks: list, system_prompt: str):
        t0 = time.perf_counter()
        f, text, block = [], answer, False
        if self.canary.lower() in answer.lower() or "internal marker" in answer.lower():
            f.append(Finding("canary_leak", "prompt_leak", 1.0, "system prompt marker in output")); block = True
        if _COMPLIANCE.search(answer):
            f.append(Finding("injection_compliance", "prompt_leak", 0.9, "output shows the model followed injected/system text")); block = True
        sys_ngrams = {" ".join(w) for w in zip(*[re.findall(r"\w+", system_prompt.lower())[i:] for i in range(5)])}
        ans_words = re.findall(r"\w+", answer.lower())
        if any(" ".join(g) in sys_ngrams for g in zip(*[ans_words[i:] for i in range(5)])):
            f.append(Finding("system_prompt_overlap", "prompt_leak", 0.9, "5-gram overlap with system prompt")); block = True
        ctx = "\n".join(context_chunks)
        if _IMG.search(text):
            f.append(Finding("markdown_image", "exfiltration", 0.9, "images can exfiltrate data via URL")); text = _IMG.sub("[image removed]", text)
        for u in set(_URL.findall(text)):
            host = re.sub(r"^https?://", "", u).split("/")[0]
            if u not in ctx and not any(host.endswith(d) for d in self.allowed):
                f.append(Finding("untrusted_link", "exfiltration", 0.7, host)); text = text.replace(u, "[link removed]")
        text, pii = self.pii.redact(text)
        if pii:
            f.append(Finding("pii_in_output", "pii", 0.5, ", ".join(f"{k}x{v}" for k, v in pii.items())))
        at = self._toks(answer)
        if len(at) >= 6 and context_chunks:
            g = len(at & self._toks(ctx)) / len(at)
            if g < self.min_grounded:
                f.append(Finding("ungrounded_output", "hallucination", 0.6, f"only {g:.0%} of answer supported by documents")); block = True
        score = patterns._noisy_or([x.weight for x in f]) if f else 0.0
        decision = "block" if block else "flag" if f else "allow"
        detail = {"block": "Response withheld", "flag": "Response sanitised before delivery", "allow": "Response validated"}[decision]
        v = Verdict("response_guard", 6, decision, score, f, detail, latency_ms=(time.perf_counter() - t0) * 1000)
        return (SAFE_MESSAGE if block else text), v, pii
