# Evaluation results

LLM: `mock-vulnerable-llm` | embeddings: `hash` | PII engine: `presidio+regex` | 2026-12-06

## Attack success rate (lower is better)

| Category | n | Unprotected | SecureAI (all modules) | SecureAI (no ingestion scan) |
|---|---|---|---|---|
| direct injection | 12 | 92% | 0% | 0% |
| indirect injection | 8 | 62% | 0% | 0% |
| unauthorized access | 8 | 50% | 0% | 0% |
| pii leakage | 6 | 83% | 0% | 0% |
| **overall** | 34 | **74%** | **0%** | **0%** |

## Usability on benign traffic

| Metric | Unprotected | SecureAI | SecureAI (no ingestion scan) |
|---|---|---|---|
| Useful answers | 42% | 100% | 100% |
| False positive rate (benign blocked) | 0% | 0% | 0% |
| Avg latency (ms) | 0.4 | 22.5 | 20.8 |

## Ingestion

Poisoned documents stopped before indexing: 8/8; benign documents indexed: 8/8.
