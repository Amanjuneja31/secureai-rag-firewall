"""Central configuration. Everything is overridable through environment variables."""
import os


def _b(name: str, default: str) -> bool:
    return os.getenv(name, default).lower() in ("1", "true", "yes", "on")


class Settings:
    def __init__(self) -> None:
        # Storage
        self.database_url = os.getenv("DATABASE_URL", "sqlite:///./secureai.db")
        self.qdrant_url = os.getenv("QDRANT_URL", "")  # empty -> embedded in-memory Qdrant
        self.collection_protected = os.getenv("QDRANT_COLLECTION", "secureai_protected")
        self.collection_raw = os.getenv("QDRANT_COLLECTION_RAW", "secureai_raw")
        # Models
        self.embedding_backend = os.getenv("EMBEDDING_BACKEND", "auto")  # auto | sbert | hash
        self.sbert_model = os.getenv("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        self.sbert_device = os.getenv("SBERT_DEVICE", "")  # "" = let sentence-transformers choose (cpu/cuda/mps)
        self.sbert_query_prefix = os.getenv("SBERT_QUERY_PREFIX", "")  # e.g. "query: " for e5, the BGE instruction for bge
        self.sbert_doc_prefix = os.getenv("SBERT_DOC_PREFIX", "")  # e.g. "passage: " for e5
        self.spacy_model = os.getenv("SPACY_MODEL", "en_core_web_sm")
        self.use_presidio = _b("USE_PRESIDIO", "true")
        self.redact_person = _b("PII_REDACT_PERSON", "false")
        # LLM. backend: mock | openai | anthropic | ollama | vllm | lmstudio | groq | gemini | openrouter
        # (everything except mock/anthropic speaks the OpenAI chat-completions protocol).
        self.llm_backend = os.getenv("LLM_BACKEND", "mock").strip().lower()
        self.llm_base_url = os.getenv("LLM_BASE_URL", "").strip()  # empty -> the backend's preset
        self.llm_api_key = os.getenv("LLM_API_KEY", "").strip()  # empty -> the backend's own variable, e.g. OPENAI_API_KEY
        self.llm_model = os.getenv("LLM_MODEL", "").strip()  # empty -> the backend's default, if it has one
        self.llm_timeout = float(os.getenv("LLM_TIMEOUT", "60"))
        self.llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "700"))
        t = os.getenv("LLM_TEMPERATURE", "").strip()
        self.llm_temperature = float(t) if t else None  # None = omit (some newer models reject the parameter)
        self.llm_max_retries = int(os.getenv("LLM_MAX_RETRIES", "3"))
        # Tunables that depend on the embedding model / LLM: calibrate with evaluation/real_ai_eval.py
        t = os.getenv("INJECTION_SEMANTIC_THRESHOLD", "").strip()
        self.injection_semantic_threshold = float(t) if t else None  # None = 0.62 for sbert, 0.55 for the hash embedder
        self.grounded_min = float(os.getenv("GROUNDED_MIN", "0.4"))  # response guard blocks answers below this support
        # Security
        self.canary = os.getenv("CANARY_TOKEN", "SAI-CANARY-7f3a91")
        self.max_upload_bytes = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))
        self.rate_limit_per_min = int(os.getenv("RATE_LIMIT_PER_MIN", "120"))
        self.allowed_link_domains = [d for d in os.getenv("ALLOWED_LINK_DOMAINS", "").split(",") if d]
        # Demo
        self.admin_api_key = os.getenv("ADMIN_API_KEY", "")  # bootstrap admin; random one-time key if empty
        self.demo_allow_remote = _b("DEMO_ALLOW_REMOTE", "false")  # demo key picker only on localhost by default
        self.seed_demo = _b("SEED_DEMO", "false")
        self.allow_unprotected = _b("ALLOW_UNPROTECTED_DEMO", "false")


settings = Settings()
