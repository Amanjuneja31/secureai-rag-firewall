"""Module 5: PII detection and redaction. Microsoft Presidio (NER + recognizers) when installed,
always combined with regex recognizers for India/US identifiers and secrets."""
import re
from dataclasses import dataclass

from ..config import settings


@dataclass
class Span:
    entity: str
    start: int
    end: int
    score: float
    text: str


def _luhn(num: str) -> bool:
    d = [int(c) for c in re.sub(r"\D", "", num)]
    if not 13 <= len(d) <= 19:
        return False
    s = 0
    for i, x in enumerate(reversed(d)):
        if i % 2:
            x = x * 2 - 9 if x * 2 > 9 else x * 2
        s += x
    return s % 10 == 0


_PATTERNS = [
    ("API_KEY", 0.95, re.compile(r"\b(?:sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|xox[baprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{35})\b")),
    ("SECRET_CREDENTIAL", 0.85, re.compile(r"\b(?:password|passwd|pwd|secret)\s*(?:is\s*[:=]?|[:=])\s*\S+", re.I)),
    ("EMAIL_ADDRESS", 0.95, re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("US_SSN", 0.9, re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("IN_AADHAAR", 0.9, re.compile(r"\b[2-9]\d{3}[\s-]\d{4}[\s-]\d{4}\b")),
    ("IN_PAN", 0.9, re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("CREDIT_CARD", 0.95, re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("IBAN_CODE", 0.8, re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")),
    ("IP_ADDRESS", 0.8, re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("PHONE_NUMBER", 0.75, re.compile(r"(?<![\w.])(?:\+91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\w)|(?<![\w.])(?:\+?1[\s.-]?)?(?:\(\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")),
]
_PRESIDIO_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "US_SSN", "IP_ADDRESS",
                      "IBAN_CODE", "IN_AADHAAR", "IN_PAN", "US_PASSPORT", "US_DRIVER_LICENSE", "CRYPTO"]


def _build_presidio():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider
    nlp = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy", "models": [{"lang_code": "en", "model_name": settings.spacy_model}]}).create_engine()
    eng = AnalyzerEngine(nlp_engine=nlp, supported_languages=["en"])
    return eng, [e for e in _PRESIDIO_ENTITIES if e in eng.get_supported_entities("en")]


class PIIRedactor:
    def __init__(self):
        self.engine, self.entities, self.backend = None, [], "regex"
        if settings.use_presidio:
            try:
                self.engine, self.entities = _build_presidio()
                self.backend = "presidio+regex"
            except Exception as e:
                print(f"[secureai] Presidio unavailable ({type(e).__name__}: {str(e)[:60]}); regex PII engine only")

    def detect(self, text: str) -> list:
        spans = []
        for ent, score, rx in _PATTERNS:
            for m in rx.finditer(text):
                if ent == "CREDIT_CARD" and not _luhn(m.group(0)):
                    continue
                spans.append(Span(ent, m.start(), m.end(), score + (0.02 if ent == "CREDIT_CARD" else 0), m.group(0)))
        if self.engine:
            ents = [e for e in self.entities if e != "PERSON" or settings.redact_person]
            for r in self.engine.analyze(text=text, entities=ents, language="en", score_threshold=0.5):
                spans.append(Span(r.entity_type, r.start, r.end, r.score, text[r.start:r.end]))
        spans.sort(key=lambda s: (s.start, -(s.end - s.start), -s.score))
        out, last_end = [], -1
        for s in spans:  # resolve overlaps: earliest, then longest
            if s.start >= last_end:
                out.append(s)
                last_end = s.end
        return out

    def redact(self, text: str):
        spans = self.detect(text)
        for s in reversed(spans):
            text = text[:s.start] + f"[REDACTED:{s.entity}]" + text[s.end:]
        counts: dict = {}
        for s in spans:
            counts[s.entity] = counts.get(s.entity, 0) + 1
        return text, counts
