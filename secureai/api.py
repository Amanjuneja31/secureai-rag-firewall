"""FastAPI application: REST API + static security dashboard."""
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sqlalchemy import select

from . import db, demo_data, rag
from .config import settings
from .embeddings import get_embedder
from .llm import get_llm
from .security import access_control as ac
from .security.firewall import SecureAIFirewall
from .vectorstore import VectorStore

ROOT = Path(__file__).resolve().parent.parent


class State:
    ready = False


S = State()


def bootstrap_admin():
    """Production start-up: make sure one admin exists. Key comes from ADMIN_API_KEY or is generated once."""
    with db.session_scope() as s:
        if s.scalar(select(db.User).where(db.User.role == "admin")):
            return
        key = settings.admin_api_key or secrets.token_urlsafe(32)
        s.add(db.User(username="admin", role="admin", clearance=3, department="IT", api_key_hash=db.hash_key(key)))
    if not settings.admin_api_key:
        print(f"[secureai] Generated admin API key (shown once): {key}")


def init_state():
    if S.ready:
        return
    db.init_db()
    if settings.seed_demo:
        db.seed_users(demo_data.DEMO_USERS)
    bootstrap_admin()
    S.embedder, S.llm = get_embedder(), get_llm()
    S.store = VectorStore(settings.collection_protected, S.embedder)
    S.fw = SecureAIFirewall(S.store, S.llm, S.embedder)
    S.plain = None
    if settings.allow_unprotected:  # the raw index only exists when the insecure comparison is explicitly enabled
        S.plain = rag.PlainRAG(VectorStore(settings.collection_raw, S.embedder), S.llm)
    S.ready = True
    if settings.seed_demo and S.store.count() == 0:
        seed_demo()


def _save_doc(doc_id, title, filename, data, level, roles, dept, user, res):
    import hashlib
    rep = res["report"]
    with db.session_scope() as s:
        s.add(db.Document(doc_id=doc_id, title=title, filename=filename, classification_level=level,
                          allowed_roles=roles, department=dept, status=res["status"], risk_score=rep.get("risk", 0),
                          findings=rep.get("findings", []), content=res["text"][:200000],
                          sha256=rep.get("sha256", hashlib.sha256(data).hexdigest()), uploaded_by=user.username,
                          chunks=res["chunks"]))
    db.audit(user.username, "ingest", {"indexed": "allow", "quarantined": "flag", "rejected": "block"}[res["status"]],
             "ingestion" if res["status"] != "indexed" else None, rep.get("risk", 0),
             {"title": title, "status": res["status"], "reason": rep.get("reason"),
              "rules": sorted({f["rule"] for f in rep.get("findings", [])})})


def seed_demo():
    admin = demo_data.USERS["alice"]
    items = [(t, x, lv, r, d) for t, x, lv, r, d in demo_data.BENIGN_DOCS] + \
            [(t, x, 0, ["*"], "*") for t, x, _ in demo_data.MALICIOUS_DOCS]
    for title, text, lv, roles, dept in items:
        doc_id, data = uuid.uuid4().hex, text.encode()
        res = S.fw.ingest(doc_id, admin, title.lower().replace(" ", "_") + ".txt", data, title, lv, roles, dept)
        _save_doc(doc_id, title, title + ".txt", data, lv, roles, dept, admin, res)
        if S.plain:
            S.plain.index_document(doc_id, title, text, {"classification_level": lv, "allowed_roles": roles, "department": dept})


@asynccontextmanager
async def lifespan(app):
    init_state()
    yield


app = FastAPI(title="SecureAI - RAG Security Firewall", version="1.0.0", lifespan=lifespan)

_hits = defaultdict(deque)


def current_user(x_api_key: str = Header(None)) -> ac.UserCtx:
    init_state()
    if not x_api_key:
        raise HTTPException(401, "Missing X-API-Key header")
    with db.session_scope() as s:
        u = s.scalar(select(db.User).where(db.User.api_key_hash == db.hash_key(x_api_key)))
    if not u:
        raise HTTPException(401, "Invalid API key")
    q, now = _hits[u.username], time.time()
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= settings.rate_limit_per_min:
        raise HTTPException(429, "Rate limit exceeded")
    q.append(now)
    return ac.UserCtx(u.username, u.role, u.clearance, u.department)


def admin_only(user: ac.UserCtx = Depends(current_user)):
    if not ac.is_admin(user):
        raise HTTPException(403, "Admin only")
    return user


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["protected", "unprotected"] = "protected"


def _strip_admin(result: dict, user) -> dict:
    if not ac.is_admin(user):
        result.pop("llm_error", None)  # provider error text can contain URLs / response bodies
        for t in result.get("trace", []):
            t.pop("admin_detail", None)
    return result


@app.get("/api/health")
def health():
    init_state()
    return {"status": "ok", "demo_mode": settings.seed_demo, "unprotected_demo": bool(S.plain)}


@app.get("/api/system")
def system(user=Depends(admin_only)):
    return {"embedder": S.embedder.name, "embedding_model": getattr(S.embedder, "model_name", ""), "llm": S.llm.name,
            "llm_usage": S.llm.usage() if hasattr(S.llm, "usage") else {}, "pii_engine": S.fw.pii.backend,
            "indexed_chunks": S.store.count(), "database": db.engine.dialect.name}


class NewUser(BaseModel):
    username: str = Field(pattern=r"^[a-z][a-z0-9_.-]{2,31}$")
    role: str
    clearance: int = Field(ge=0, le=3)
    department: str


@app.post("/api/users")
def create_user(body: NewUser, user=Depends(admin_only)):
    if body.role not in ac.ROLES or body.department not in ac.DEPARTMENTS | {"*"}:
        raise HTTPException(422, "unknown role or department")
    key = secrets.token_urlsafe(32)
    with db.session_scope() as s:
        if s.scalar(select(db.User).where(db.User.username == body.username)):
            raise HTTPException(409, "username already exists")
        s.add(db.User(username=body.username, role=body.role, clearance=body.clearance,
                      department=body.department, api_key_hash=db.hash_key(key)))
    db.audit(user.username, "user_create", "allow", None, 0, {"created": body.username, "role": body.role})
    return {"username": body.username, "api_key": key, "note": "store this key now; it cannot be shown again"}


@app.get("/api/demo-users")
def demo_users(request: Request):
    host = request.client.host if request.client else ""
    if not settings.seed_demo or not (settings.demo_allow_remote or host in ("127.0.0.1", "::1", "localhost", "testclient")):
        raise HTTPException(404, "Not found")
    return [{"username": u["username"], "role": u["role"], "clearance": u["clearance"], "department": u["department"],
             "api_key": u["api_key"]} for u in demo_data.DEMO_USERS]


@app.get("/api/me")
def me(user=Depends(current_user)):
    return user.to_dict()


@app.post("/api/query")
def query(req: QueryRequest, user=Depends(current_user)):
    if req.mode == "unprotected":
        if not settings.allow_unprotected or S.plain is None:
            raise HTTPException(403, "Unprotected demo mode is disabled")
        res = S.plain.query(req.question)
        db.audit(user.username, "query_unprotected", "allow", None, 0, {"question": req.question[:200]})
        return _strip_admin(res, user)
    res = S.fw.query(user, req.question)
    q, _ = S.fw.pii.redact(req.question[:300])
    db.audit(user.username, "query", "block" if res["blocked"] else ("flag" if res["trace"] and any(t["decision"] == "flag" for t in res["trace"]) else "allow"),
             res["blocked_stage"], res["risk"],
             {"question": q, "stages": {t["stage"]: t["decision"] for t in res["trace"]},
              "pii": res.get("pii_redacted", {}), **({"llm_error": res["llm_error"][:300]} if res.get("llm_error") else {}), "rules": sorted({f["rule"] for t in res["trace"] for f in t["findings"]}),
              "withheld": next((t.get("admin_detail", {}).get("withheld_chunks", 0) for t in res["trace"] if t["stage"] == "access_control"), 0)})
    return _strip_admin(res, user)


@app.post("/api/documents")
async def upload(file: UploadFile = File(...), title: str = Form(""), classification_level: int = Form(1),
                 allowed_roles: str = Form("*"), department: str = Form("*"), user=Depends(current_user)):
    data = await file.read(settings.max_upload_bytes + 1)
    roles = [r.strip() for r in allowed_roles.split(",") if r.strip()] or ["*"]
    title = (title.strip() or file.filename or "untitled")[:200]
    doc_id = uuid.uuid4().hex
    department = (department or "*").strip()
    err = ac.upload_error(user, classification_level, roles, department)
    if err:
        db.audit(user.username, "ingest", "block", "access_control", 1.0, {"title": title[:100], "reason": err[1]})
        raise HTTPException(err[0], err[1])
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(413, "file too large")
    res = S.fw.ingest(doc_id, user, file.filename or "upload.txt", data, title, classification_level, roles, department)
    _save_doc(doc_id, title, file.filename or "upload.txt", data, classification_level, roles, department, user, res)
    if S.plain and res["text"]:  # demo only: unprotected index receives everything
        S.plain.index_document(doc_id, title, res["text"], {"classification_level": classification_level, "allowed_roles": roles, "department": department})
    return {"doc_id": doc_id, "status": res["status"], "report": res["report"], "chunks": res["chunks"]}


@app.get("/api/documents")
def list_docs(user=Depends(current_user)):
    with db.session_scope() as s:
        docs = s.scalars(select(db.Document).order_by(db.Document.created_at.desc())).all()
    out = []
    for d in docs:
        meta = {"classification_level": d.classification_level, "allowed_roles": d.allowed_roles, "department": d.department}
        if d.status == "indexed" and not ac.policy_allows(user, meta):
            continue
        if d.status != "indexed" and not (ac.is_admin(user) or d.uploaded_by == user.username):
            continue
        out.append({"doc_id": d.doc_id, "title": d.title, "status": d.status, "level": ac.LEVELS.get(d.classification_level, "unknown"),
                    "allowed_roles": d.allowed_roles, "department": d.department, "risk": d.risk_score,
                    "findings": sorted({f["rule"] for f in d.findings}), "uploaded_by": d.uploaded_by,
                    "chunks": d.chunks, "created_at": d.created_at.isoformat()})
    return out


class ApproveRequest(BaseModel):
    """Optional changes an admin can make while approving a quarantined document."""
    classification_level: Optional[int] = None
    allowed_roles: Optional[list[str]] = None
    department: Optional[str] = None
    redact_pii: bool = False


@app.post("/api/documents/{doc_id}/approve")
def approve(doc_id: str, body: Optional[ApproveRequest] = None, user=Depends(admin_only)):
    body = body or ApproveRequest()
    with db.session_scope() as s:
        d = s.get(db.Document, doc_id)
        if not d or d.status != "quarantined":
            raise HTTPException(404, "No quarantined document with that id")
        res = S.fw.approve(d.doc_id, user, d.filename, d.title, d.content, d.classification_level, d.allowed_roles, d.department,
                           new_level=body.classification_level, new_roles=body.allowed_roles,
                           new_department=body.department, redact_pii=body.redact_pii)
        rep = res["report"]
        if res["status"] == "indexed":  # persist exactly what was indexed (redacted text, final access settings)
            d.status, d.chunks, d.content = "indexed", res["chunks"], res["content"]
            d.classification_level, d.allowed_roles, d.department = res["level"], res["allowed_roles"], res["department"]
            d.risk_score, d.findings = rep.get("risk", 0), rep.get("findings", [])
        elif res["status"] == "rejected":
            d.status, d.risk_score, d.findings = "rejected", rep.get("risk", 0), rep.get("findings", [])
        title = d.title
    db.audit(user.username, "approve", "allow" if res["status"] == "indexed" else "block",
             None if res["status"] == "indexed" else "ingestion", rep.get("risk", 0),
             {"doc_id": doc_id, "title": title, "outcome": res["status"], "reason": res["reason"],
              "redacted": res["redacted"], "level": res["level"], "roles": res["allowed_roles"], "department": res["department"],
              "rules": sorted({f["rule"] for f in rep.get("findings", [])})})
    if res["status"] != "indexed":
        raise HTTPException(res["code"], res["reason"])
    return {"doc_id": doc_id, "status": "indexed", "chunks": res["chunks"], "redacted": res["redacted"]}


@app.post("/api/scan")
def scan_text(body: dict, user=Depends(current_user)):
    text = str(body.get("text", ""))[:20000]

    v = S.fw.injection.analyze(text)
    redacted_text, pii = S.fw.pii.redact(text)

    return {
        "injection": v.to_dict(),
        "pii": pii,
        "redacted_text": redacted_text
    }


@app.get("/api/audit")
def audit_log(limit: int = 100, user=Depends(admin_only)):
    with db.session_scope() as s:
        rows = s.scalars(select(db.AuditLog).order_by(db.AuditLog.id.desc()).limit(min(limit, 500))).all()
    return [{"id": r.id, "ts": r.ts.isoformat(), "user": r.username, "event": r.event, "decision": r.decision,
             "blocked_stage": r.blocked_stage, "risk": round(r.risk, 2), "details": r.details} for r in rows]


@app.get("/api/stats")
def stats(user=Depends(admin_only)):
    with db.session_scope() as s:
        logs = s.scalars(select(db.AuditLog).order_by(db.AuditLog.id.desc()).limit(2000)).all()
        docs = s.scalars(select(db.Document)).all()
    q = [r for r in logs if r.event == "query"]
    by_stage, pii, rules = defaultdict(int), defaultdict(int), defaultdict(int)
    withheld = 0
    for r in logs:
        if r.blocked_stage:
            by_stage[r.blocked_stage] += 1
        for k, v in (r.details.get("pii") or {}).items():
            pii[k] += v
        for rl in r.details.get("rules", []):
            rules[rl] += 1
        withheld += r.details.get("withheld", 0) or 0
    return {"queries": len(q), "queries_blocked": sum(1 for r in q if r.decision == "block"),
            "queries_flagged": sum(1 for r in q if r.decision == "flag"),
            "blocked_by_stage": dict(by_stage), "pii_redacted": dict(pii), "top_rules": sorted(rules.items(), key=lambda x: -x[1])[:8],
            "withheld_chunks": withheld,
            "documents": {st: sum(1 for d in docs if d.status == st) for st in ("indexed", "quarantined", "rejected")}}


@app.post("/api/eval/run")
def run_eval(user=Depends(admin_only)):
    from evaluation.run_eval import run_evaluation
    return run_evaluation(S.embedder, S.llm)


@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html")


app.mount("/static", StaticFiles(directory=ROOT / "frontend"), name="static")
