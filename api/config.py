# Konfigurasi sederhana lewat environment variable
import os

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
MCP_URL = os.getenv("MCP_URL", "http://localhost:8001/mcp")

# Ollama lokal (jalan di host, diakses dari container lewat host.docker.internal)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3:latest")
EMBEDDING_DIM = 1024  # dimensi vector bge-m3

COLLECTION_NAME = "dokumen_hr"

# Sesuai keputusan teknis di README (nilai awal, perlu dievaluasi lebih lanjut)
# Retrieval 2 tahap: ambil RETRIEVAL_CANDIDATES via vector search dulu,
# baru rerank turunin ke TOP_K sebelum masuk context LLM.
RETRIEVAL_CANDIDATES = int(os.getenv("RETRIEVAL_CANDIDATES", "10"))
TOP_K = 5
SCORE_THRESHOLD = float(os.getenv("SCORE_THRESHOLD", "0.3"))
