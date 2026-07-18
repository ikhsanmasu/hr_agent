# Konfigurasi khusus modul evaluasi (terpisah dari api/config.py)
import os

# Dataset: Vectara Open RAG Benchmark (subset arxiv, lihat github.com/vectara/open-rag-bench)
DATASET_BASE_URL = "https://huggingface.co/datasets/vectara/open_ragbench/resolve/main/pdf/arxiv"
QUERIES_URL = f"{DATASET_BASE_URL}/queries.json"
QRELS_URL = f"{DATASET_BASE_URL}/qrels.json"
ANSWERS_URL = f"{DATASET_BASE_URL}/answers.json"
CORPUS_URL_TEMPLATE = f"{DATASET_BASE_URL}/corpus/{{doc_id}}.json"
CORPUS_LIST_URL = "https://huggingface.co/api/datasets/vectara/open_ragbench/tree/main/pdf/arxiv/corpus"

# Default: folder di dalam repo ini (api/benchmark/data), di-gitignore karena
# lumayan besar. Sengaja bukan di /app biar ikut ke-bundle pas `docker build`
# (COPY . .) tanpa perlu volume terpisah, dan bisa dipakai juga di luar Docker.
CACHE_DIR = os.getenv("EVAL_CACHE_DIR", os.path.join(os.path.dirname(__file__), "data"))
SAMPLE_SIZE = int(os.getenv("EVAL_SAMPLE_SIZE", "20"))

EVAL_COLLECTION_NAME = "dokumen_eval_benchmark"

# LLM judge buat nilai faithfulness dkk, sengaja lewat OpenRouter (terpisah dari
# LLM utama yang pakai Ollama lokal) biar penilaiannya independen/lebih reliable.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-4o-mini")

# Target metrik sesuai README section 3 (Evaluasi)
TARGETS = {
    "recall_at_k": 0.90,
    "precision_at_k": 0.80,
    "faithfulness": 0.90,
    "answer_relevancy": 0.85,
    "context_precision": 0.80,
    "context_recall": 0.90,
}
