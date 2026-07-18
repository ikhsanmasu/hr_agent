# Index dokumen benchmark ke collection Qdrant khusus evaluasi (terpisah dari collection produksi)
import uuid

from qdrant_client.models import Distance, PointStruct, VectorParams

import chunking
import config as app_config
import rag
from . import config as eval_config
from . import dataset
from logger import get_logger

log = get_logger("benchmark.indexer")


def eval_collection_ready() -> bool:
    if not rag.qdrant.collection_exists(eval_config.EVAL_COLLECTION_NAME):
        return False
    info = rag.qdrant.get_collection(eval_config.EVAL_COLLECTION_NAME)
    return (info.points_count or 0) > 0


def get_indexed_doc_ids() -> set[str]:
    if not rag.qdrant.collection_exists(eval_config.EVAL_COLLECTION_NAME):
        return set()

    doc_ids = set()
    offset = None
    while True:
        points, offset = rag.qdrant.scroll(
            collection_name=eval_config.EVAL_COLLECTION_NAME,
            with_payload=True,
            limit=200,
            offset=offset,
        )
        doc_ids.update(p.payload.get("doc_id") for p in points)
        if offset is None:
            break
    return doc_ids


def _index_corpus_doc(doc_id: str, corpus_doc: dict) -> int:
    points = []
    for section in corpus_doc.get("sections", []):
        text = (section.get("text") or "").strip()
        if not text:
            continue
        chunks = chunking.chunk_text(text)
        vectors = rag.embed(chunks)
        for chunk, vector in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "doc_id": doc_id,
                        "section_id": section.get("section_id"),
                        "text": chunk,
                    },
                )
            )
    if points:
        rag.qdrant.upsert(collection_name=eval_config.EVAL_COLLECTION_NAME, points=points)
    return len(points)


def ensure_full_corpus_indexed(log_every: int = 25) -> int:
    """
    Index SEMUA dokumen di corpus dataset (bukan cuma yang direferensikan sample query),
    biar collection eval punya dokumen "pengganggu" yang bikin retrieval realistis
    (gak cuma milih di antara dokumen yang udah pasti benar). Incremental & idempotent,
    aman dipanggil ulang tiap startup -- dokumen yang udah ke-index bakal di-skip.
    Bisa makan waktu lama (~1000 dokumen) tapi cuma perlu sekali karena persist di Qdrant.
    """
    if not rag.qdrant.collection_exists(eval_config.EVAL_COLLECTION_NAME):
        log.info(f"Bikin collection eval: {eval_config.EVAL_COLLECTION_NAME}")
        rag.qdrant.create_collection(
            collection_name=eval_config.EVAL_COLLECTION_NAME,
            vectors_config=VectorParams(size=app_config.EMBEDDING_DIM, distance=Distance.COSINE),
        )

    all_doc_ids = dataset.list_all_corpus_doc_ids()
    already_indexed = get_indexed_doc_ids()
    needed_doc_ids = sorted(set(all_doc_ids) - already_indexed)
    if not needed_doc_ids:
        log.info(f"Full corpus sudah ke-index semua ({len(all_doc_ids)} dokumen), skip")
        return 0

    log.info(f"Index full corpus: {len(needed_doc_ids)} dokumen baru dari total {len(all_doc_ids)} (bisa lama)")
    total_chunks = 0
    for i, doc_id in enumerate(needed_doc_ids, start=1):
        try:
            corpus_doc = dataset.load_corpus_doc(doc_id)
            total_chunks += _index_corpus_doc(doc_id, corpus_doc)
        except Exception:
            log.exception(f"Gagal index dokumen {doc_id}, skip")
        if i % log_every == 0:
            log.info(f"Progress full-corpus index: {i}/{len(needed_doc_ids)} dokumen ({total_chunks} chunk)")
    log.info(f"Full-corpus index selesai: {total_chunks} chunk baru dari {len(needed_doc_ids)} dokumen")
    return total_chunks


def ensure_indexed(samples: list[dict]) -> int:
    """
    Pastikan semua dokumen unik yang dibutuhkan sample query sudah ke-index.
    Cuma index dokumen yang belum ada (incremental), gak rebuild dari nol tiap kali dipanggil.
    """
    if not rag.qdrant.collection_exists(eval_config.EVAL_COLLECTION_NAME):
        log.info(f"Bikin collection eval: {eval_config.EVAL_COLLECTION_NAME}")
        rag.qdrant.create_collection(
            collection_name=eval_config.EVAL_COLLECTION_NAME,
            vectors_config=VectorParams(size=app_config.EMBEDDING_DIM, distance=Distance.COSINE),
        )

    already_indexed = get_indexed_doc_ids()
    needed_doc_ids = {s["doc_id"] for s in samples} - already_indexed
    if not needed_doc_ids:
        log.info("Semua dokumen sample sudah ke-index, skip")
        return 0

    log.info(f"Index {len(needed_doc_ids)} dokumen baru ke '{eval_config.EVAL_COLLECTION_NAME}'")
    total_chunks = 0
    for doc_id in sorted(needed_doc_ids):
        try:
            corpus_doc = dataset.load_corpus_doc(doc_id)
            total_chunks += _index_corpus_doc(doc_id, corpus_doc)
        except Exception:
            log.exception(f"Gagal index dokumen {doc_id}, skip")
    log.info(f"Index selesai: {total_chunks} chunk baru dari {len(needed_doc_ids)} dokumen")
    return total_chunks
