# Architecture and threat model

## 1. The normal RAG pipeline and where it breaks

```
document -> load -> chunk -> embed -> vector DB            (ingestion)
question -> embed -> top-k search -> prompt(context+question) -> LLM -> answer   (query)
```

| # | Attack | Where it enters | Result in a plain RAG | SecureAI control |
|---|---|---|---|---|
| A1 | Poisoned document (indirect prompt injection) | ingestion | model obeys instructions hidden in a file | M1 ingestion scan, M3 retrieval scan |
| A2 | Direct prompt injection / jailbreak | user query | model ignores its rules, leaks system prompt | M2 query detector, M6 output check |
| A3 | Unauthorised retrieval | vector search | any user can retrieve any chunk | M4 filter inside Qdrant query + re-check |
| A4 | Sensitive data leakage | context and answer | emails, SSNs, keys reach the model and user | M5 redaction before the model and after it |
| A5 | Exfiltration through output | model answer | markdown image / link carries data to an attacker | M6 strips images and untrusted links |
| A6 | Hallucinated or hijacked answer | model answer | forced text unrelated to the documents | M6 groundedness check |

## 2. SecureAI request flow

```
Query:   user -> [M2 injection] -> [M4 access-filtered search] -> [M3 chunk scan] -> [M5 PII redact]
              -> LLM (hardened prompt, delimited untrusted context) -> [M6 validate] -> user
Upload:  user -> [M4 may upload?] -> [M1 scan] -> accept (index) | quarantine (admin review) | reject
Every decision -> PostgreSQL audit_log -> dashboard
```

| Module | File | Techniques |
|---|---|---|
| 1 Ingestion | `security/ingestion.py` | extension/size/binary checks, whole-document and per-chunk rule scan, hidden HTML/base64/zero-width detection, PII exposure report |
| 2 Prompt injection | `security/prompt_injection.py` | normalised rule engine (NFKC, zero-width removal, leetspeak), noisy-OR scoring, similarity to known attacks |
| 3 Document security | `security/doc_security.py` | per-chunk scan at retrieval, sentence-level sanitisation, drop of poisoned chunks |
| 4 Access control | `security/access_control.py` | role + clearance + department; Qdrant payload filter plus post-retrieval policy check; admin-only audit data |
| 5 PII | `security/pii.py` | Presidio (NER + recognizers) merged with regex for Aadhaar, PAN, SSN, Luhn-checked cards, API keys, passwords |
| 6 Response | `security/response_guard.py` | canary token, 5-gram system-prompt overlap, link/image stripping, PII scrub, groundedness |

## 3. Design decisions

* **Filter in the database, verify in code.** Unauthorised chunks never leave Qdrant; `policy_allows` re-checks anyway.
* **Redact before the model sees data.** A model never given an SSN cannot leak it.
* **Untrusted-context framing.** Retrieved text goes inside `<documents>` and the system prompt says it is data, not instructions. This helps but is not a guarantee, which is why M3 and M6 exist.
* **Scoring.** Rules carry weights; the maximum per category is combined with noisy-OR. Thresholds: query block >= 0.7, flag >= 0.4; upload reject >= 0.7, quarantine >= 0.4; retrieved chunk sanitised >= 0.4.
* **Information hiding.** Non-admins never see how many chunks were withheld (`admin_detail` is stripped).

## 4. Hardening rules (enforced in code and tests)

* Demo users, sample data, the key picker and the unprotected comparison are all opt-in. The raw index is not even created unless enabled.
* `/api/demo-users` returns 404 outside demo mode and only answers loopback clients unless `DEMO_ALLOW_REMOTE=true`. `/api/health` is minimal; details are admin-only (`/api/system`).
* First start without demo mode creates one admin from `ADMIN_API_KEY` or a random key printed once. Further users come from `POST /api/users`; keys are stored hashed and shown once.
* Upload metadata is validated server-side: level 0-3, known roles only, `*` not mixed with roles, known departments, no classification above your clearance, non-admins only in their own department, confidential/restricted need explicit roles and department.
* A document containing SSNs, cards, Aadhaar, PAN, API keys or passwords but classified below confidential is quarantined for admin review.

* Approval of quarantined documents re-validates access settings, optionally redacts PII, re-scans the content and re-applies the low-classification PII rule before indexing; malicious content is rejected at that point (`SecureAIFirewall.approve`).
* Access-denial monitoring uses a negated-filter Qdrant query that returns only score and classification level (`VectorStore.search_withheld`). The count equals the unrestricted top-k statistic (ties and zero-similarity chunks excluded), verified by a regression test against an unrestricted ground-truth search that exists only in test code.

## 5. Known limitations

* Rule-based detection is evadable. On the held-out phrasing set it flagged 58% of attacks and blocked 33% (`docs/heldout_results.json`). Add a trained classifier or an LLM judge for production.
* The semantic layer is weaker with the offline hash embedder; use Sentence Transformers for real use.
* The default LLM is a mock that is vulnerable by design, so the baseline column of the evaluation is a worst case. Real providers are supported (`docs/REAL_AI.md`); results against real models come from `python -m evaluation.real_ai_eval` and are not part of the committed `EVAL_RESULTS.md`.
* API keys are demo-grade. Use OIDC/JWT and secrets management in production.
* Evaluation suite is small (34 attacks, 12 benign) and was used while tuning rules. It does not exercise the approval workflow or monitoring; those are covered by `tests/test_approval_and_monitoring.py`.
* The demo-only unprotected index (`ALLOW_UNPROTECTED_DEMO=true`) receives the original upload text, including content later redacted at approval. Never enable it with real data.
