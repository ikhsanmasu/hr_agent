# Bagian RAG: embedding (BGE-M3 via Ollama lokal) + vector store (Qdrant) + rerank (Qwen3-8B lokal)
import json
import uuid

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

import config
from logger import get_logger

log = get_logger("rag")

embedding_client = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")
qdrant = QdrantClient(url=config.QDRANT_URL)


def init_collection():
    if not qdrant.collection_exists(config.COLLECTION_NAME):
        log.info(f"Bikin collection Qdrant: {config.COLLECTION_NAME}")
        qdrant.create_collection(
            collection_name=config.COLLECTION_NAME,
            vectors_config=VectorParams(size=config.EMBEDDING_DIM, distance=Distance.COSINE),
        )


def embed(texts: list[str]) -> list[list[float]]:
    response = embedding_client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def index_chunks(filename: str, chunks: list[str]):
    log.info(f"Embedding {len(chunks)} chunk dari {filename}...")
    vectors = embed(chunks)
    points = []
    for chunk, vector in zip(chunks, vectors):
        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"filename": filename, "text": chunk},
            )
        )
    qdrant.upsert(collection_name=config.COLLECTION_NAME, points=points)


def rerank(query: str, candidates: list[dict], top_n: int) -> list[dict]:
    """
    Rerank kandidat pakai LLM lokal (listwise, satu kali panggilan LLM buat semua kandidat)
    sebelum dimasukkan ke context. Kalau kandidat udah <= top_n gak perlu rerank -- vector
    similarity aja cukup, hemat satu LLM round-trip.
    """
    if len(candidates) <= top_n:
        return candidates

    numbered = "\n\n".join(f"[{i}] {c['text'][:400]}" for i, c in enumerate(candidates))
    prompt = (
        f"Pertanyaan: {query}\n\n"
        f"Daftar kandidat konteks:\n{numbered}\n\n"
        'Urutkan index kandidat dari yang PALING relevan ke PALING TIDAK relevan '
        'untuk menjawab pertanyaan di atas. Jawab HANYA JSON, contoh: {"ranked_indices": [2, 0, 4, 1, 3]}'
    )
    try:
        response = embedding_client.chat.completions.create(
            model=config.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        data = json.loads(response.choices[0].message.content or "{}")
        order = [i for i in data.get("ranked_indices", []) if isinstance(i, int) and 0 <= i < len(candidates)]
        order += [i for i in range(len(candidates)) if i not in order]  # jaga-jaga kalau ada index yang kelewat
        reranked = [candidates[i] for i in order[:top_n]]
        log.info(f"Rerank '{query}': {len(candidates)} kandidat -> top {len(reranked)}")
        return reranked
    except Exception as e:
        log.warning(f"Rerank gagal ({e}), fallback ke urutan similarity score")
        return candidates[:top_n]


def search(query: str) -> list[dict]:
    query_vector = embed([query])[0]

    # ambil kandidat lebih banyak dari TOP_K dulu (tanpa threshold) biar semua
    # skornya kelihatan di log dan rerank punya cukup pilihan buat dievaluasi
    result = qdrant.query_points(
        collection_name=config.COLLECTION_NAME,
        query=query_vector,
        limit=config.RETRIEVAL_CANDIDATES,
        with_payload=True,
    )

    candidates = [
        {
            "filename": p.payload.get("filename", ""),
            "score": p.score,
            "text": p.payload.get("text", ""),
        }
        for p in result.points
    ]

    if candidates:
        score_str = ", ".join(f"{h['filename']}={h['score']:.4f}" for h in candidates)
    else:
        score_str = "(collection kosong / belum ada dokumen)"
    log.info(f"RAG search '{query}' -> kandidat: {score_str}")

    above_threshold = [h for h in candidates if h["score"] >= config.SCORE_THRESHOLD]
    log.info(
        f"RAG search '{query}' -> {len(above_threshold)}/{len(candidates)} lolos threshold={config.SCORE_THRESHOLD}"
    )

    return rerank(query, above_threshold, config.TOP_K)
