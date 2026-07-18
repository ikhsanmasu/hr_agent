# Metrik retrieval: Recall@K, Precision@K, MRR, NDCG@K
# qrels dataset ini cuma punya 1 (doc_id, section_id) relevan per query, jadi
# perhitungan di bawah disederhanakan untuk kasus single-relevant-item.
import math


def _find_rank(hits: list[dict], gt_doc_id: str, gt_section_id) -> int | None:
    for i, h in enumerate(hits, start=1):
        if h["doc_id"] == gt_doc_id and h["section_id"] == gt_section_id:
            return i
    return None


def recall_at_k(hits: list[dict], gt_doc_id: str, gt_section_id, k: int) -> float:
    return 1.0 if _find_rank(hits[:k], gt_doc_id, gt_section_id) else 0.0


def precision_at_k(hits: list[dict], gt_doc_id: str, gt_section_id, k: int) -> float:
    return (1.0 / k) if _find_rank(hits[:k], gt_doc_id, gt_section_id) else 0.0


def reciprocal_rank(hits: list[dict], gt_doc_id: str, gt_section_id) -> float:
    rank = _find_rank(hits, gt_doc_id, gt_section_id)
    return (1.0 / rank) if rank else 0.0


def ndcg_at_k(hits: list[dict], gt_doc_id: str, gt_section_id, k: int) -> float:
    rank = _find_rank(hits[:k], gt_doc_id, gt_section_id)
    if not rank:
        return 0.0
    # cuma ada 1 dokumen relevan -> ideal DCG = 1 (posisi 1), jadi NDCG = DCG
    return 1.0 / math.log2(rank + 1)
