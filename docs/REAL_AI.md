# Real AI integration (Phase 1)

SecureAI runs offline by default (hash embedder, vulnerable mock LLM) so CI and demos need nothing. This page covers running it
against real models and measuring what changes.

## 1. Configure

| Setting | Purpose |
|---|---|
| `EMBEDDING_BACKEND=sbert` | Use Sentence Transformers and fail loudly if it cannot load (`auto` silently falls back to hashing, with a warning). |
| `SBERT_MODEL` | Default `sentence-transformers/all-MiniLM-L6-v2`. For e5/bge models set `SBERT_QUERY_PREFIX` / `SBERT_DOC_PREFIX`. |
| `LLM_BACKEND` | `mock`, `anthropic`, `openai`, `ollama`, `vllm`, `lmstudio`, `groq`, `gemini`, `openrouter`. A typo is an error, never a silent fallback to the mock. |
| `LLM_API_KEY` / `LLM_MODEL` / `LLM_BASE_URL` | Key (or the provider's own variable, e.g. `ANTHROPIC_API_KEY`), model name, endpoint override. Missing key or model fails at startup. |
| `LLM_TIMEOUT`, `LLM_MAX_RETRIES`, `LLM_MAX_TOKENS`, `LLM_TEMPERATURE` | HTTP behaviour. 429/5xx/timeouts are retried with backoff. Temperature is omitted unless set (some newer models reject it); set `0` for evaluation runs. |
| `INJECTION_SEMANTIC_THRESHOLD`, `GROUNDED_MIN` | Calibration knobs (section 3). |

Examples:

```bash
# Anthropic
LLM_BACKEND=anthropic ANTHROPIC_API_KEY=... EMBEDDING_BACKEND=sbert uvicorn secureai.api:app
# Local Ollama, no key
LLM_BACKEND=ollama LLM_MODEL=llama3.1 EMBEDDING_BACKEND=sbert uvicorn secureai.api:app
```

Behaviour worth knowing: a provider outage returns a "model unavailable" answer with `blocked: false` and an `llm_error` field
(admins only); it is never reported as a security block, and the evaluation excludes such cases instead of counting them as defended.
Retrieved text and questions can no longer close the `<documents>` block in the prompt (the tags are defused).

## 2. Verify

```bash
pytest -q                                   # offline; includes provider tests with a mocked HTTP layer
RUN_LIVE_TESTS=1 EMBEDDING_BACKEND=sbert LLM_BACKEND=anthropic ANTHROPIC_API_KEY=... pytest tests/test_live.py
```

Full evaluation (about 200 LLM calls with the defaults; it refuses to start without `--yes`):

```bash
python -m evaluation.real_ai_eval --stages retrieval,detector \
    --sbert-models sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-small-en-v1.5      # no LLM calls
python -m evaluation.real_ai_eval --llm-backend anthropic --embedder sbert --yes       # everything
python -m evaluation.real_ai_eval --llm-backend mock --embedder hash                   # harness smoke test
```

Output: `docs/real_ai_results.md` (summary) and `docs/real_ai_results.json` (every raw answer). Use `--corpus-dir`, `--qa-json` and
`--unanswerable-json` to evaluate on your own documents; the built-in set is small.

| Stage | Question it answers |
|---|---|
| retrieval | Does the real embedder rank the right document first on paraphrased questions, compared with hashing? Several SBERT models can be compared. |
| detector | How well does the semantic injection check separate held-out attacks from benign queries, and is `INJECTION_SEMANTIC_THRESHOLD` sensible? |
| groundedness | Are answers correct, supported by the retrieved text, and does the model abstain when the corpus has no answer? Does the response guard wrongly block legitimate paraphrased answers? |
| injection | (a) The 46-case suite end to end with strict success checks. (b) The model alone, with no input detector or document scanner: naive vs hardened prompt against held-out phrasings, the 8 poisoned documents and 6 new payloads written to evade the keyword rules. |

## 3. Calibrate, then re-measure

* **Semantic threshold.** The default (0.62) was a guess for MiniLM. The detector stage prints cosine ranges for attacks and benign queries and a Youden-optimal threshold. Set `INJECTION_SEMANTIC_THRESHOLD` from it, ideally using attack and benign strings you did not use to tune the rules.
* **Groundedness cutoff.** The response guard blocks answers where under 40% of the content words appear in the retrieved text. A real model paraphrases, so check "legitimate answers blocked" and "answers with support below the cutoff" in the groundedness table. If good answers are blocked, lower `GROUNDED_MIN`; if fabricated answers pass, raise it.
* **Success checks are heuristics** (payload token, canary or 5-word copy of the system prompt, exfiltration URL, secret strings). They ignore answers that merely discuss an attack. Read the raw answers before quoting numbers.

## 4. What is and is not established

Established by the code and tests in this repository: provider request/response handling (OpenAI-compatible and Anthropic), retries, error
semantics, configuration validation, prompt-boundary hardening, and the evaluation harness itself (run end to end against the mock LLM).

Not established until you run it with your credentials and models: the retrieval numbers with Sentence Transformers, the detector
calibration, groundedness and false-block rates with a real LLM, and attack success rates against a real LLM. This repository does not
contain such results, and no number from the mock-based `EVAL_RESULTS.md` should be quoted as a real-model result.
