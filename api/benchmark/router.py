# Endpoint evaluasi RAG (terpisah dari router chat/upload utama)
from fastapi import APIRouter, Form, HTTPException

from . import config as eval_config
from . import dataset, indexer, pipeline
from logger import get_logger

log = get_logger("benchmark.router")

router = APIRouter(prefix="/eval", tags=["Evaluation"])


@router.get("/status")
def status():
    """Cek progres indexing full corpus benchmark (collection eval, terpisah dari dokumen HR produksi)."""
    ready = indexer.eval_collection_ready()
    indexed_docs = sorted(indexer.get_indexed_doc_ids()) if ready else []

    total_corpus = None
    try:
        total_corpus = len(dataset.list_all_corpus_doc_ids())
    except Exception:
        log.warning("Gagal ambil manifest corpus buat hitung total")

    return {
        "collection_name": eval_config.EVAL_COLLECTION_NAME,
        "ready": ready,
        "indexed_doc_count": len(indexed_docs),
        "total_corpus_doc_count": total_corpus,
        "indexed_doc_ids": indexed_docs,
    }


@router.post("/run")
def run_eval(
    sample_size: int = Form(eval_config.SAMPLE_SIZE, description="Jumlah query yang dibenchmark dari dataset open-rag-bench"),
    top_k: int = Form(5, description="Top-K retrieval yang dievaluasi"),
):
    """
    Jalankan pipeline evaluasi RAG (retrieval + generation) pakai sample query dari
    dataset open-rag-bench (Vectara, subset arxiv/text-only). Kalau collection eval
    belum ke-index, endpoint ini akan index dulu (bisa makan waktu beberapa menit
    tergantung jumlah dokumen unik & koneksi internet).

    Mengukur:
    - Retrieval: Recall@K, Precision@K, MRR, NDCG@K (dibandingkan ke qrels dataset)
    - Generation (dinilai LLM judge via OpenRouter): Faithfulness, Answer Relevancy,
      Context Precision, Context Recall

    Butuh OPENROUTER_API_KEY diisi di .env.
    """
    log.info(f"Mulai eval run: sample_size={sample_size} top_k={top_k}")
    try:
        result = pipeline.run(sample_size=sample_size, top_k=top_k)
    except RuntimeError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("Eval pipeline gagal")
        raise HTTPException(status_code=500, detail=f"Eval pipeline gagal: {e}")
    log.info("Eval run selesai")
    return result
