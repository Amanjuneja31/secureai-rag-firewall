"""PostgreSQL (SQLite for local dev) persistence: users, documents, audit log."""
import hashlib
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from sqlalchemy.pool import StaticPool

from .config import settings


class Base(DeclarativeBase):
    pass


def _now():
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True)
    role: Mapped[str] = mapped_column(String(32))
    clearance: Mapped[int] = mapped_column(Integer)
    department: Mapped[str] = mapped_column(String(32))
    api_key_hash: Mapped[str] = mapped_column(String(64), unique=True)


class Document(Base):
    __tablename__ = "documents"
    doc_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    title: Mapped[str] = mapped_column(String(200))
    filename: Mapped[str] = mapped_column(String(200))
    classification_level: Mapped[int] = mapped_column(Integer)
    allowed_roles: Mapped[list] = mapped_column(JSON)
    department: Mapped[str] = mapped_column(String(32))
    status: Mapped[str] = mapped_column(String(16))  # indexed | quarantined | rejected
    risk_score: Mapped[float] = mapped_column(Float, default=0.0)
    findings: Mapped[list] = mapped_column(JSON, default=list)
    content: Mapped[str] = mapped_column(Text, default="")
    sha256: Mapped[str] = mapped_column(String(64))
    uploaded_by: Mapped[str] = mapped_column(String(64))
    chunks: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(primary_key=True)
    ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_now, index=True)
    username: Mapped[str] = mapped_column(String(64))
    event: Mapped[str] = mapped_column(String(32))  # query | ingest | approve | access
    decision: Mapped[str] = mapped_column(String(16))
    blocked_stage: Mapped[str] = mapped_column(String(32), nullable=True)
    risk: Mapped[float] = mapped_column(Float, default=0.0)
    details: Mapped[dict] = mapped_column(JSON, default=dict)


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


_kw = {}
if settings.database_url.startswith("sqlite"):
    _kw["connect_args"] = {"check_same_thread": False}
    if ":memory:" in settings.database_url:
        _kw["poolclass"] = StaticPool
engine = create_engine(settings.database_url, **_kw)
SessionLocal = sessionmaker(engine, expire_on_commit=False)


def init_db():
    Base.metadata.create_all(engine)


@contextmanager
def session_scope():
    s = SessionLocal()
    try:
        yield s
        s.commit()
    except Exception:
        s.rollback()
        raise
    finally:
        s.close()


def audit(username, event, decision, blocked_stage=None, risk=0.0, details=None):
    with session_scope() as s:
        s.add(AuditLog(username=username, event=event, decision=decision, blocked_stage=blocked_stage,
                       risk=risk, details=details or {}))


def seed_users(users: list):
    with session_scope() as s:
        for u in users:
            if not s.scalar(select(User).where(User.username == u["username"])):
                s.add(User(username=u["username"], role=u["role"], clearance=u["clearance"],
                           department=u["department"], api_key_hash=hash_key(u["api_key"])))
