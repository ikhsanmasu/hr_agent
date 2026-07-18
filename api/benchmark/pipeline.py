# Orkestrasi pipeline evaluasi: retrieve -> generate -> nilai retrieval & generation metrics
import time
from concurrent.futures import ThreadPoolExecutor

import agent
import config as app_config
import rag
from . import config as eval_config
from . import dataset, indexer, judge, metrics
from logger import get_logger

log = get_logger("benchmark.pipeline")

GEN_SYSTEM_PROMPT = (
    "Jawab pertanyaan HANYA berdasarkan konteks yang diberikan. "
    "Kalau jawabannya tidak ada di konteks, jawab 'Tidak ada informasi yang cukup'. "
    "Jawab singkat dan langsung."
)


def _retrieve(query: str, top_k: int) -> list[dict]:
    query_vector = rag.embed([query])[0]
    result = rag.qdrant.query_points(
        collection_name=eval_config.EVAL_COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "doc_id": p.payload.get("doc_id"),
            "section_id": p.payload.get("section_id"),
            "text": p.payload.get("text", ""),
            "score": p.score,
        }
        for p in result.points
    ]


def _generate(query: str, hits: list[dict]) -> str:
    context = "\n\n---\n\n".join(h["text"] for h in hits)
    resp = agent.llm.chat.completions.create(
        model=app_config.LLM_MODEL,
        messages=[
            {"role": "system", "content": GEN_SYSTEM_PROMPT},
            {"role": "user", "content": f"Konteks:\n{context}\n\nPertanyaan: {query}"},
        ],
    )
    return resp.choices[0].message.content or ""


def _score_generation(query: str, context_text: str, answer: str, reference_answer: str) -> dict:
    # 4 panggilan judge dijalanin paralel biar gak nunggu 4x lipat
    with ThreadPoolExecutor(max_workers=4) as pool:
        f_faith = pool.submit(judge.faithfulness, context_text, answer)
        f_rel = pool.submit(judge.answer_relevancy, query, answer)
        f_cp = pool.submit(judge.context_precision, query, context_text)
        f_cr = pool.submit(judge.context_recall, reference_answer, context_text)
        faith_score, faith_reason = f_faith.result()
        rel_score, rel_reason = f_rel.result()
        cp_score, cp_reason = f_cp.result()
        cr_score, cr_reason = f_cr.result()

    return {
        "scores": {
            "faithfulness": faith_score,
            "answer_relevancy": rel_score,
            "context_precision": cp_score,
            "context_recall": cr_score,
        },
        "reasoning": {
            "faithfulness": faith_reason,
            "answer_relevancy": rel_reason,
            "context_precision": cp_reason,
            "context_recall": cr_reason,
        },
    }


def _aggregate(results: list[dict]) -> dict:
    if not results:
        return {}
    n = len(results)

    def avg(fn):
        return round(sum(fn(r) for r in results) / n, 4)

    summary = {
        "recall_at_k": avg(lambda r: r["retrieval_metrics"]["recall_at_k"]),
        "precision_at_k": avg(lambda r: r["retrieval_metrics"]["precision_at_k"]),
        "mrr": avg(lambda r: r["retrieval_metrics"]["mrr"]),
        "ndcg_at_k": avg(lambda r: r["retrieval_metrics"]["ndcg_at_k"]),
        "faithfulness": avg(lambda r: r["generation_metrics"]["faithfulness"]),
        "answer_relevancy": avg(lambda r: r["generation_metrics"]["answer_relevancy"]),
        "context_precision": avg(lambda r: r["generation_metrics"]["context_precision"]),
        "context_recall": avg(lambda r: r["generation_metrics"]["context_recall"]),
    }
    for key, target in eval_config.TARGETS.items():
        if key in summary:
            summary[f"{key}_pass"] = summary[key] >= target
    return summary


def run(sample_size: int | None = None, top_k: int = 5) -> dict:
    if not eval_config.OPENROUTER_API_KEY:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum diset. Diperlukan untuk LLM judge (faithfulness, "
            "answer relevancy, dll). Isi di file .env lalu restart service."
        )

    t0 = time.time()
    samples = dataset.load_sample(sample_size)
    indexer.ensure_indexed(samples)

    per_query = []
    for s in samples:
        q_t0 = time.time()
        log.info(f"Eval query: \"{s['query'][:60]}\"")

        hits = _retrieve(s["query"], top_k)
        answer = _generate(s["query"], hits)
        context_text = "\n\n".join(h["text"] for h in hits)

        gen = _score_generation(s["query"], context_text, answer, s["reference_answer"])

        per_query.append(
            {
                "query_id": s["query_id"],
                "query": s["query"],
                "ground_truth": {"doc_id": s["doc_id"], "section_id": s["section_id"]},
                "reference_answer": s["reference_answer"],
                "generated_answer": answer,
                "retrieved": [
                    {"doc_id": h["doc_id"], "section_id": h["section_id"], "score": round(h["score"], 4)}
                    for h in hits
                ],
                "retrieval_metrics": {
                    "recall_at_k": metrics.recall_at_k(hits, s["doc_id"], s["section_id"], top_k),
                    "precision_at_k": metrics.precision_at_k(hits, s["doc_id"], s["section_id"], top_k),
                    "mrr": metrics.reciprocal_rank(hits, s["doc_id"], s["section_id"]),
                    "ndcg_at_k": metrics.ndcg_at_k(hits, s["doc_id"], s["section_id"], top_k),
                },
                "generation_metrics": gen["scores"],
                "judge_reasoning": gen["reasoning"],
                "latency_sec": round(time.time() - q_t0, 2),
            }
        )
        log.info(f"Eval query selesai ({per_query[-1]['latency_sec']}s)")

    summary = _aggregate(per_query)
    summary["sample_size"] = len(samples)
    summary["top_k"] = top_k
    summary["total_latency_sec"] = round(time.time() - t0, 2)

    return {"summary": summary, "targets": eval_config.TARGETS, "details": per_query}
