# Entry point API - FastAPI + Swagger UI (/docs)
import io
import threading

from fastapi import FastAPI, Form, HTTPException, UploadFile
from pypdf import PdfReader

import agent
import chunking
import rag
from benchmark.router import router as eval_router
from logger import get_logger
from models import ChatResponse, UploadResponse

log = get_logger("api")

app = FastAPI(
    title="HR Internal Chatbot",
    description="Chatbot internal HR: tanya jawab dokumen (RAG) + cek sisa cuti (MCP tool). "
    "Upload dokumen dulu lewat /upload, lalu tanya lewat /chat. "
    "Endpoint /eval buat benchmark kualitas RAG pakai dataset open-rag-bench.",
    version="0.1.0",
)
app.include_router(eval_router)


def _auto_index_eval_dataset():
    # jalan di thread terpisah biar gak nge-block startup HR chat utama.
    # index FULL corpus (~1000 dokumen) biar retrieval diuji ketemu dokumen
    # "pengganggu" beneran, bukan cuma milih di antara dokumen yang udah pasti benar.
    # Bisa makan waktu lama di run pertama, tapi persist di Qdrant jadi run berikutnya instan.
    try:
        from benchmark import indexer as eval_indexer

        log.info("Auto-index FULL corpus benchmark (background, bisa lama di run pertama)...")
        eval_indexer.ensure_full_corpus_indexed()
        log.info("Auto-index full corpus benchmark selesai.")
    except Exception:
        log.exception("Auto-index dataset benchmark gagal (endpoint /eval/run tetap bisa dipakai, akan index dokumen yang dibutuhkan on-demand)")


@app.on_event("startup")
def startup():
    log.info("Starting up, init Qdrant collection...")
    rag.init_collection()
    threading.Thread(target=_auto_index_eval_dataset, daemon=True).start()
    log.info("Ready.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile):
    """Upload dokumen HR (PDF atau Markdown), lalu di-chunk dan di-index ke Qdrant."""
    filename = file.filename or "unknown"
    content = await file.read()
    log.info(f"Upload diterima: {filename} ({len(content)} bytes)")

    if filename.lower().endswith(".pdf"):
        reader = PdfReader(io.BytesIO(content))
        text = "\n\n".join(page.extract_text() or "" for page in reader.pages)
    elif filename.lower().endswith(".md"):
        text = content.decode("utf-8")
    else:
        raise HTTPException(status_code=400, detail="Format tidak didukung. Hanya .pdf dan .md")

    if not text.strip():
        raise HTTPException(status_code=400, detail="Dokumen kosong / teks tidak bisa diekstrak")

    chunks = chunking.chunk_text(text)
    rag.index_chunks(filename, chunks)
    log.info(f"Selesai index {filename}: {len(chunks)} chunk")

    return UploadResponse(
        filename=filename,
        total_chunks=len(chunks),
        message="Dokumen berhasil di-index",
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(
    question: str = Form(..., description="Pertanyaan ke chatbot HR"),
    employee_id: str = Form("", description="Isi kalau mau tanya sisa cuti, contoh: EMP001"),
):
    """Tanya ke chatbot HR. Isi employee_id kalau mau tanya sisa cuti (contoh: EMP001)."""
    if not question.strip():
        raise HTTPException(status_code=400, detail="Pertanyaan tidak boleh kosong")

    employee_id = employee_id.strip() or None
    log.info(f"Chat masuk: \"{question}\" (employee_id={employee_id})")

    try:
        result = await agent.answer_question(question, employee_id)
    except Exception as e:
        log.exception("Gagal memproses pertanyaan")
        raise HTTPException(status_code=500, detail=f"Gagal memproses pertanyaan: {e}")

    log.info(f"Chat selesai: tool_used={result['tool_used']} sources={len(result['sources'])}")
    return ChatResponse(**result)
