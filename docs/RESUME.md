# Resume description

**SecureAI: RAG Security Firewall** | Python, FastAPI, Qdrant, Sentence Transformers, Microsoft Presidio, PostgreSQL, Docker

* Built a six-layer security firewall for RAG applications, covering document ingestion scanning, prompt-injection detection, retrieved-content sanitisation, role-based access control, PII redaction and output validation.
* Enforced role, clearance and department-based access policies during vector retrieval, with additional security checks before content reaches the LLM.
* Developed an obfuscation-aware detection pipeline using Unicode normalisation, hidden HTML and encoded-payload checks, alongside PII detection for Aadhaar, PAN, SSN, payment cards and API keys.
* Built an evaluation harness comparing protected and unprotected pipelines. In a controlled 34-attack mock-LLM evaluation, attack success decreased from 74% to 0%; a separate held-out set showed 58% detection and 33% blocking.
* Implemented a FastAPI service, audit logging, security dashboard, document quarantine and approval workflow, and Docker Compose deployment.

## Interview talking points

* Why access filtering must happen during vector retrieval, not only after retrieval.
* How direct and indirect prompt injection are detected and mitigated.
* Why rule-based detection can miss novel attacks, as shown by held-out testing.
* Why the mock LLM is deliberately vulnerable and why mock results cannot establish real-model security.
* How Gemini was used for real-model evaluation and what limitations remain.
