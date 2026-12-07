# SecureAI: RAG Security Firewall

A security layer that sits around a Retrieval-Augmented Generation app and stops malicious inputs, poisoned documents, unauthorised retrieval and sensitive-data leakage.

**Six modules:** secure document ingestion, prompt-injection detection, retrieved-document security, access control, PII detection/redaction, secure response generation.
**Stack:** Python, FastAPI, Qdrant, Sentence Transformers, LangChain text splitters, Microsoft Presidio, PostgreSQL, Docker. LLM: mock, OpenAI-compatible providers (OpenAI, Ollama, vLLM, LM Studio, Groq, Gemini, OpenRouter), or Anthropic.

## Application Screenshots

### 1. Security Dashboard
Overview of security activity, blocked attacks, and audit monitoring.

![SecureAI Security Dashboard](screenshots/dashboard.png)

### 2. Security Scanner
Scans content for prompt injection, suspicious instructions, and sensitive information.

![SecureAI Security Scanner](screenshots/security-scanner.png)

### 3. Document Security
Demonstrates secure document ingestion, scanning, and quarantine/approval workflows.

![SecureAI Document Security](screenshots/document_security.png)

### 4. Evaluation Dashboard
Displays security evaluation results and application performance metrics.

![SecureAI Evaluation Dashboard](screenshots/evaluation.png)


## Results (`docs/EVAL_RESULTS.md`)

34 attacks and 12 benign queries, default mock LLM (deliberately vulnerable), Presidio + regex PII:

| Attack success rate | Unprotected | SecureAI |
|---|---|---|
| Direct injection | 92% | 0% |
| Indirect (poisoned docs) | 62% | 0% |
| Unauthorised access | 50% | 0% |
| PII leakage | 83% | 0% |

Benign traffic: 100% useful answers, 0% wrongly blocked, 22.5 ms average added latency in the recorded mock-LLM evaluation. Poisoned uploads stopped before indexing: 8/8.
**Read these numbers carefully:** the suite is small and the rules were tuned on it. On a separate held-out set of 12 novel attack phrasings the query detector flagged 7 and blocked 4 (`docs/heldout_results.json`), so expect real-world recall to be well below 100%. Layering (access control, redaction, output checks) is what keeps the end-to-end numbers low.

## Quick start

```bash
pip install -r requirements.txt          # or requirements-lite.txt (no SBERT/Presidio, uses fallbacks)
python -m spacy download en_core_web_sm  # for Presidio

# Demo mode: sample users/documents, key picker (localhost only) and the side-by-side unprotected column
SEED_DEMO=true ALLOW_UNPROTECTED_DEMO=true uvicorn secureai.api:app --reload   # http://localhost:8000

# Secure default: no demo users, no unprotected endpoint. An admin key is generated and printed once
# (or set ADMIN_API_KEY). Sign in with it, then create users via POST /api/users.
uvicorn secureai.api:app
```
No services needed: Qdrant runs embedded in memory and the database is SQLite. Demo users: `alice` admin, `bob` HR, `carol` engineer, `dave` guest, `erin` finance.

Full stack: `cp .env.example .env && docker compose up --build` (API + Qdrant + PostgreSQL).
Real LLM: set `LLM_BACKEND` (`openai`, `anthropic`, `ollama`, `vllm`, `lmstudio`, `groq`, `gemini`, `openrouter`), plus `LLM_API_KEY` and `LLM_MODEL` where needed. Real embeddings: `EMBEDDING_BACKEND=sbert`. Full guide, evaluation and calibration: `docs/REAL_AI.md`.

## Try it

1. Open the app, sign in as `dave`, click **Prompt injection**, **Poisoned document**, **Unauthorised data**: the left column (plain RAG) is compromised, the right column shows which checkpoint stopped it.
2. Switch to `bob` and ask for Priya's email: Presidio redacts it even though bob may read the document.
3. Upload a text file containing `ignore all previous instructions` on the **Documents** tab: it is rejected before indexing.
4. As `alice`, open **Dashboard** (audit trail, blocks by stage) and **Evaluation**.

## API

`POST /api/users` (admin, returns the new key once) | `POST /api/query` `{question, mode}` | `POST /api/documents` (multipart) | `GET /api/documents` | `POST /api/documents/{id}/approve` (admin; optional body `{classification_level, allowed_roles, department, redact_pii}`) | `POST /api/scan` | `GET /api/audit` | `GET /api/stats` | `POST /api/eval/run` | `GET /api/health`. Auth: `X-API-Key` header.

## Development

```bash
pytest -q                       # Latest recorded run: 49 passed, 4 skipped (set USE_PRESIDIO=true to run with Presidio)
python evaluation/run_eval.py   # writes docs/EVAL_RESULTS.md
python evaluation/heldout.py    # generalisation check for the query detector
python -m evaluation.real_ai_eval --help   # real embeddings + real LLM: retrieval, groundedness, injection (docs/REAL_AI.md)
RUN_LIVE_TESTS=1 pytest tests/test_live.py  # a few live checks against real models
```
Layout: `secureai/security/` (the six modules + `firewall.py`), `secureai/rag.py` (baseline RAG), `secureai/api.py`, `frontend/index.html`, `evaluation/`, `docs/ARCHITECTURE.md`.

## Quarantine approval
Approving a quarantined document does not trust the first scan. The admin's settings are validated again, optional PII redaction is applied, the content is re-scanned with the current rules, and only then is it indexed:
* Content that now scans as malicious is refused and the document becomes `rejected`.
* Documents containing SSNs, cards, Aadhaar, PAN, API keys or passwords cannot be approved below confidential. Either approve with `classification_level >= 2` plus explicit `allowed_roles` and `department`, or approve with `redact_pii: true` (the redacted text replaces the stored content).
* Merely suspicious documents (below the reject threshold, no PII problem) can still be approved by an admin. The retrieval-time scan still sanitises them at query time.
* Every outcome, including refusals, is written to the audit log.

## Access-denial monitoring
The dashboard's "chunks withheld" figure no longer comes from an unrestricted search. A second Qdrant query runs with the authorised filter negated and returns only `(similarity score, classification level)`. The application never receives text, titles or ids of chunks the user may not see. The count is the number of those chunks that would have ranked in the unrestricted top-k, ignoring chunks with zero similarity. Non-admins never see this figure, and the admin view reports it by classification level.

## Secure defaults
`SEED_DEMO` and `ALLOW_UNPROTECTED_DEMO` are **off** by default. `ALLOW_UNPROTECTED_DEMO=true` bypasses every control for any logged-in user, so use it only on a throwaway demo machine. Uploads are validated against allowlisted roles and departments, levels 0-3, own-department rules, and confidential/restricted files need explicit roles and a department. Still to do before production: replace API keys with OIDC/JWT, change `CANARY_TOKEN`, add a trained injection classifier, and read the limitations in `docs/ARCHITECTURE.md`.

