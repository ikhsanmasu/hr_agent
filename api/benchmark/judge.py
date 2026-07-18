# LLM-as-judge buat menilai kualitas generation (faithfulness dkk), pakai OpenRouter
import json
import re

from openai import OpenAI

from . import config as eval_config
from logger import get_logger

log = get_logger("benchmark.judge")

client = OpenAI(base_url=eval_config.OPENROUTER_BASE_URL, api_key=eval_config.OPENROUTER_API_KEY)

JUDGE_SYSTEM_PROMPT = (
    'Kamu adalah evaluator RAG yang ketat dan objektif. '
    'Selalu jawab HANYA dengan JSON valid: {"score": <angka 0.0-1.0>, "reasoning": "<alasan singkat>"}'
)


def _ask_judge(prompt: str) -> tuple[float, str]:
    try:
        resp = client.chat.completions.create(
            model=eval_config.JUDGE_MODEL,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        content = resp.choices[0].message.content or ""
        try:
            data = json.loads(content)
            return float(data.get("score", 0.0)), str(data.get("reasoning", ""))
        except (json.JSONDecodeError, TypeError, ValueError):
            match = re.search(r'"?score"?\s*[:=]\s*(\d(?:\.\d+)?)', content)
            score = float(match.group(1)) if match else 0.0
            return score, content[:300]
    except Exception as e:
        log.warning(f"Judge gagal: {e}")
        return 0.0, f"error: {e}"


def faithfulness(context: str, answer: str) -> tuple[float, str]:
    prompt = f"""Konteks:
{context}

Jawaban yang dihasilkan sistem:
{answer}

Nilai seberapa jauh jawaban di atas SEPENUHNYA didukung oleh konteks (tanpa halusinasi/klaim di luar konteks).
Skor 1.0 = semua klaim didukung penuh oleh konteks, 0.0 = jawaban tidak berdasar konteks sama sekali."""
    return _ask_judge(prompt)


def answer_relevancy(question: str, answer: str) -> tuple[float, str]:
    prompt = f"""Pertanyaan:
{question}

Jawaban:
{answer}

Nilai seberapa relevan jawaban tersebut menjawab pertanyaan (bukan menilai kebenaran faktual, hanya relevansi).
Skor 1.0 = sangat relevan dan langsung menjawab, 0.0 = tidak nyambung sama sekali."""
    return _ask_judge(prompt)


def context_precision(question: str, context: str) -> tuple[float, str]:
    prompt = f"""Pertanyaan:
{question}

Konteks yang diambil sistem retrieval:
{context}

Nilai proporsi konteks di atas yang benar-benar relevan untuk menjawab pertanyaan (bukan noise/tidak nyambung).
Skor 1.0 = seluruh konteks relevan, 0.0 = tidak ada bagian yang relevan."""
    return _ask_judge(prompt)


def context_recall(reference_answer: str, context: str) -> tuple[float, str]:
    prompt = f"""Jawaban referensi (ground truth):
{reference_answer}

Konteks yang diambil sistem retrieval:
{context}

Nilai apakah konteks di atas mengandung informasi yang CUKUP untuk menyusun jawaban referensi tersebut.
Skor 1.0 = informasi lengkap tersedia di konteks, 0.0 = informasi sama sekali tidak ada di konteks."""
    return _ask_judge(prompt)
