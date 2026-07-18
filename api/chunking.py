# Chunking sederhana berbasis paragraf.
# Target ~800 token per chunk, toleransi sampai ~1000 token (sesuai README).
# Estimasi token pakai pendekatan kasar 1 token ~ 4 karakter.

TARGET_TOKENS = 800
MAX_TOKENS = 1000


def estimate_tokens(text: str) -> int:
    return len(text) // 4


def chunk_text(text: str) -> list[str]:
    # pecah per paragraf dulu biar konteksnya gak kepotong di tengah kalimat
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    chunks = []
    buffer = ""
    for p in paragraphs:
        # kalau buffer + paragraf berikutnya sudah lewat target, tutup chunk-nya
        if buffer and estimate_tokens(buffer + p) > TARGET_TOKENS:
            chunks.append(buffer.strip())
            buffer = ""
        buffer += p + "\n\n"

    if buffer.strip():
        chunks.append(buffer.strip())

    # jaga-jaga kalau ada satu paragraf yang kepanjangan, potong paksa
    result = []
    max_chars = MAX_TOKENS * 4
    for c in chunks:
        while len(c) > max_chars:
            result.append(c[:max_chars])
            c = c[max_chars:]
        if c.strip():
            result.append(c)

    return result
