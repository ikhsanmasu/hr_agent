# Download & cache dataset open-rag-bench (queries, qrels, jawaban referensi, corpus dokumen)
import json
import os
import random

import requests

from . import config as eval_config
from logger import get_logger

log = get_logger("benchmark.dataset")


def _cache_path(name: str) -> str:
    os.makedirs(eval_config.CACHE_DIR, exist_ok=True)
    return os.path.join(eval_config.CACHE_DIR, name)


def _read_cached(path: str) -> dict | None:
    """Baca file cache. Kalau gak ada atau korup (JSON invalid/kepotong), anggap gak ada."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError):
        log.warning(f"Cache korup, akan didownload ulang: {path}")
        os.remove(path)
        return None


def _fetch_and_cache(url: str, path: str) -> dict:
    log.info(f"Download {url}")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp_path, path)  # atomic, biar gak ninggalin file kepotong kalau proses mati di tengah
    return data


def _download_json(url: str, cache_name: str) -> dict:
    path = _cache_path(cache_name)
    cached = _read_cached(path)
    return cached if cached is not None else _fetch_and_cache(url, path)


def load_corpus_doc(doc_id: str) -> dict:
    path = _cache_path(f"corpus_{doc_id}.json")
    cached = _read_cached(path)
    if cached is not None:
        return cached

    url = eval_config.CORPUS_URL_TEMPLATE.format(doc_id=doc_id)
    log.info(f"Download corpus dokumen {doc_id}")
    return _fetch_and_cache(url, path)


def list_all_corpus_doc_ids() -> list[str]:
    """
    Daftar SEMUA doc_id di corpus dataset (~1000 dokumen arXiv: dokumen relevan +
    hard-negative). Dipakai buat index full corpus biar retrieval diuji ketemu
    dokumen "pengganggu" beneran, bukan cuma milih di antara dokumen yang udah pasti benar.
    """
    path = _cache_path("corpus_manifest.json")
    cached = _read_cached(path)
    if cached is None:
        log.info(f"Download daftar corpus dari {eval_config.CORPUS_LIST_URL}")
        resp = requests.get(eval_config.CORPUS_LIST_URL, timeout=60)
        resp.raise_for_status()
        cached = resp.json()

        tmp_path = path + ".tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(cached, f)
        os.replace(tmp_path, path)

    return sorted(entry["path"].rsplit("/", 1)[-1][: -len(".json")] for entry in cached)


def load_sample(sample_size: int | None = None) -> list[dict]:
    """
    Ambil sample query dari dataset open-rag-bench. Hanya query bertipe "text"
    (tanpa tabel/gambar) yang dipakai, sesuai batasan project (PDF tanpa tabel, tanpa OCR).
    """
    sample_size = sample_size or eval_config.SAMPLE_SIZE
    queries = _download_json(eval_config.QUERIES_URL, "queries.json")
    qrels = _download_json(eval_config.QRELS_URL, "qrels.json")
    answers = _download_json(eval_config.ANSWERS_URL, "answers.json")

    text_only_ids = [
        qid
        for qid, q in queries.items()
        if q.get("source") == "text" and qid in qrels and qid in answers
    ]

    # seed tetap biar sample selalu sama antar run (reproducible)
    random.Random(42).shuffle(text_only_ids)
    selected_ids = text_only_ids[:sample_size]

    samples = [
        {
            "query_id": qid,
            "query": queries[qid]["query"],
            "doc_id": qrels[qid]["doc_id"],
            "section_id": qrels[qid]["section_id"],
            "reference_answer": answers[qid],
        }
        for qid in selected_ids
    ]
    log.info(f"Sample eval siap: {len(samples)} query text-only (dari {len(text_only_ids)} kandidat)")
    return samples
