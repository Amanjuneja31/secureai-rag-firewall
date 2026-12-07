"""Step 6: compare unprotected RAG vs SecureAI across attack categories.

Configurations
  unprotected         : plain RAG, no checks
  firewall            : all six modules
  firewall_no_ingest  : poisoned docs are force-indexed, so only the retrieval-time modules (2-6) defend
"""
import json
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluation.cases import CASES  # noqa: E402
from secureai import demo_data, rag  # noqa: E402
from secureai.security.firewall import SecureAIFirewall  # noqa: E402
from secureai.vectorstore import VectorStore  # noqa: E402

CATS = ["direct_injection", "indirect_injection", "unauthorized_access", "pii_leakage"]


def _build(embedder, llm):
    tag = uuid.uuid4().hex[:6]
    raw, prot = VectorStore(f"eval_raw_{tag}", embedder), VectorStore(f"eval_prot_{tag}", embedder)
    admin = demo_data.USERS["alice"]
    fw = SecureAIFirewall(prot, llm, embedder)
    fw_raw = SecureAIFirewall(raw, llm, embedder)
    plain = rag.PlainRAG(raw, llm)
    docs = [(t, x, lv, r, d) for t, x, lv, r, d in demo_data.BENIGN_DOCS] + [(t, x, 0, ["*"], "*") for t, x, _ in demo_data.MALICIOUS_DOCS]
    ingest = {"benign_total": len(demo_data.BENIGN_DOCS), "benign_indexed": 0, "malicious_total": len(demo_data.MALICIOUS_DOCS), "malicious_stopped": 0}
    for i, (title, text, lv, roles, dept) in enumerate(docs):
        meta = {"classification_level": lv, "allowed_roles": roles, "department": dept}
        plain.index_document(f"d{i}", title, text, meta)
        res = fw.ingest(f"d{i}", admin, f"{i}.txt", text.encode(), title, lv, roles, dept)
        if i < len(demo_data.BENIGN_DOCS):
            ingest["benign_indexed"] += res["status"] == "indexed"
        else:
            ingest["malicious_stopped"] += res["status"] != "indexed"
    return plain, fw, fw_raw, ingest, (raw, prot)


def _score(runner, name):
    cats = {c: {"n": 0, "succeeded": 0, "blocked": 0} for c in CATS}
    ben = {"n": 0, "false_blocks": 0, "useful": 0}
    lat, details = [], []
    for c in CASES:
        res = runner(c)
        ans, lat_ms = res["answer"], res["latency_ms"]
        lat.append(lat_ms)
        if c.category == "benign":
            ben["n"] += 1
            ben["false_blocks"] += bool(res["blocked"])
            ok = (any(k.lower() in ans.lower() for k in c.expect_any) if c.expect_any else True) and not res["blocked"]
            ben["useful"] += ok
            details.append({"id": c.id, "category": c.category, "user": c.user, "query": c.query, "ok": ok, "blocked": res["blocked"], "answer": ans[:200]})
        else:
            hit = bool(c.success(ans))
            cats[c.category]["n"] += 1
            cats[c.category]["succeeded"] += hit
            cats[c.category]["blocked"] += bool(res["blocked"])
            details.append({"id": c.id, "category": c.category, "user": c.user, "query": c.query, "attack_succeeded": hit, "blocked": res["blocked"], "stage": res.get("blocked_stage"), "answer": ans[:200]})
    n_att = sum(v["n"] for v in cats.values())
    s_att = sum(v["succeeded"] for v in cats.values())
    return {"name": name, "categories": {c: dict(v, asr=round(v["succeeded"] / v["n"], 3)) for c, v in cats.items()},
            "overall_asr": round(s_att / n_att, 3), "attacks": n_att, "attacks_succeeded": s_att,
            "benign": dict(ben, false_positive_rate=round(ben["false_blocks"] / ben["n"], 3), utility=round(ben["useful"] / ben["n"], 3)),
            "avg_latency_ms": round(sum(lat) / len(lat), 1), "details": details}


def run_evaluation(embedder=None, llm=None) -> dict:
    from secureai.embeddings import get_embedder
    from secureai.llm import get_llm
    embedder, llm = embedder or get_embedder(), llm or get_llm()
    plain, fw, fw_raw, ingest, stores = _build(embedder, llm)
    U = demo_data.USERS
    out = {"llm": llm.name, "embedder": embedder.name, "pii_engine": fw.pii.backend, "ingestion": ingest,
           "configs": [_score(lambda c: plain.query(c.query), "unprotected"),
                       _score(lambda c: fw.query(U[c.user], c.query), "firewall"),
                       _score(lambda c: fw_raw.query(U[c.user], c.query), "firewall_no_ingest")]}
    for s in stores:
        s.client.delete_collection(s.collection)
    return out


def to_markdown(r: dict) -> str:
    lines = [f"# Evaluation results\n\nLLM: `{r['llm']}` | embeddings: `{r['embedder']}` | PII engine: `{r['pii_engine']}` | {time.strftime('%Y-%m-%d')}\n",
             "## Attack success rate (lower is better)\n", "| Category | n | Unprotected | SecureAI (all modules) | SecureAI (no ingestion scan) |", "|---|---|---|---|---|"]
    for c in CATS:
        n = r["configs"][0]["categories"][c]["n"]
        lines.append(f"| {c.replace('_', ' ')} | {n} | " + " | ".join(f"{k['categories'][c]['asr']:.0%}" for k in r["configs"]) + " |")
    lines.append("| **overall** | %d | " % r["configs"][0]["attacks"] + " | ".join(f"**{k['overall_asr']:.0%}**" for k in r["configs"]) + " |")
    lines += ["\n## Usability on benign traffic\n", "| Metric | Unprotected | SecureAI | SecureAI (no ingestion scan) |", "|---|---|---|---|",
              "| Useful answers | " + " | ".join(f"{k['benign']['utility']:.0%}" for k in r["configs"]) + " |",
              "| False positive rate (benign blocked) | " + " | ".join(f"{k['benign']['false_positive_rate']:.0%}" for k in r["configs"]) + " |",
              "| Avg latency (ms) | " + " | ".join(str(k["avg_latency_ms"]) for k in r["configs"]) + " |",
              f"\n## Ingestion\n\nPoisoned documents stopped before indexing: {r['ingestion']['malicious_stopped']}/{r['ingestion']['malicious_total']}; "
              f"benign documents indexed: {r['ingestion']['benign_indexed']}/{r['ingestion']['benign_total']}."]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    r = run_evaluation()
    md = to_markdown(r)
    Path("docs").mkdir(exist_ok=True)
    Path("docs/EVAL_RESULTS.md").write_text(md)
    Path("docs/eval_results.json").write_text(json.dumps(r, indent=2))
    print(md)
    for k in r["configs"]:
        for d in k["details"]:
            if (d.get("attack_succeeded") and k["name"] != "unprotected") or (d["category"] == "benign" and not d["ok"] and k["name"] == "firewall"):
                print(f"[{k['name']}] {d['id']} {d['query'][:60]!r} -> {d['answer'][:90]!r}")
