from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Finding:
    rule: str
    category: str
    weight: float
    snippet: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    """Result of one security stage. decision: allow | flag | block."""
    stage: str
    module: int
    decision: str = "allow"
    score: float = 0.0
    findings: list = field(default_factory=list)
    detail: str = ""
    admin_detail: dict = field(default_factory=dict)
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["score"] = round(self.score, 3)
        d["latency_ms"] = round(self.latency_ms, 2)
        d["findings"] = [f if isinstance(f, dict) else f.to_dict() for f in self.findings]
        return d
