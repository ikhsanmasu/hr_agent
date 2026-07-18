# AI Agent: LLM (Qwen3-8B via Ollama lokal) yang bisa milih sendiri
# mau retrieve dokumen (RAG) atau panggil tool cek sisa cuti (MCP), termasuk manggil
# beberapa tool/beberapa query RAG sekaligus kalau pertanyaan user multi-intent.
# Sesuai decision flow di README.
import json

from fastmcp import Client as MCPClient
from openai import OpenAI

import config
import rag
from logger import get_logger

log = get_logger("agent")

llm = OpenAI(base_url=config.OLLAMA_BASE_URL, api_key="ollama")

SYSTEM_PROMPT = """Kamu adalah asisten HR internal perusahaan.
Tugasmu menjawab pertanyaan karyawan seputar kebijakan HR, SOP, dan FAQ.

Aturan:
1. Kalau pertanyaan butuh informasi dari dokumen HR, panggil tool search_hr_documents.
2. Kalau karyawan tanya sisa cuti, panggil tool check_leave_balance (butuh employee_id).
3. Kalau satu pesan user mengandung beberapa hal sekaligus (misal nanya dua topik dokumen
   berbeda, atau nanya dokumen DAN sisa cuti bareng), panggil SEMUA tool yang relevan
   dalam satu balasan (boleh panggil search_hr_documents lebih dari sekali dengan query
   berbeda-beda, dan/atau bareng check_leave_balance) -- jangan satu-satu bertahap kalau
   bisa sekaligus.
4. Jawab HANYA berdasarkan hasil dokumen/tool. Kalau tidak ketemu jawabannya, bilang saja tidak tahu dan sarankan hubungi tim HR.
5. Jawab dalam Bahasa Indonesia, singkat dan jelas.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_hr_documents",
            "description": (
                "Cari informasi di dokumen internal HR (kebijakan, SOP, FAQ). "
                "Kalau pertanyaan mencakup beberapa topik berbeda, panggil tool ini "
                "beberapa kali dengan query yang berbeda-beda dalam satu balasan."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Kata kunci / pertanyaan pencarian"}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_leave_balance",
            "description": "Cek sisa cuti karyawan berdasarkan employee_id (contoh: EMP001).",
            "parameters": {
                "type": "object",
                "properties": {
                    "employee_id": {"type": "string", "description": "ID karyawan"}
                },
                "required": ["employee_id"],
            },
        },
    },
]


async def call_check_leave_balance(employee_id: str) -> str:
    # panggil tool check_leave_balance di MCP server
    async with MCPClient(config.MCP_URL) as mcp:
        result = await mcp.call_tool("check_leave_balance", {"employee_id": employee_id})
        return result.content[0].text


def _merge_sources(existing: list[dict], new_hits: list[dict]) -> list[dict]:
    # gabung + dedupe sumber dari beberapa panggilan search_hr_documents dalam satu turn
    # (LLM bisa manggil tool ini lebih dari sekali kalau pertanyaan multi-topik), lalu
    # dipangkas ke TOP_K biar citation akhir tetap ringkas dan konsisten sama context budget.
    combined = {(h["filename"], h["text"]): h for h in existing}
    for h in new_hits:
        key = (h["filename"], h["text"])
        if key not in combined or h["score"] > combined[key]["score"]:
            combined[key] = h
    return sorted(combined.values(), key=lambda h: h["score"], reverse=True)[: config.TOP_K]


async def answer_question(question: str, employee_id: str | None = None) -> dict:
    user_content = question
    if employee_id:
        user_content += f"\n\n(employee_id saya: {employee_id})"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]

    sources = []
    tool_used = False

    # loop tool calling, dibatasi 5 iterasi biar gak muter terus
    for iteration in range(5):
        log.info(f"Panggil LLM (iterasi {iteration + 1})")
        response = llm.chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            tools=TOOLS,
        )
        msg = response.choices[0].message

        # kalau LLM sudah kasih jawaban final, selesai
        if not msg.tool_calls:
            log.info(f"LLM jawab langsung tanpa tool call: \"{msg.content}\"")
            return {"answer": msg.content or "", "sources": sources, "tool_used": tool_used}

        messages.append(msg)
        for tool_call in msg.tool_calls:
            args = json.loads(tool_call.function.arguments)
            log.info(f"LLM manggil tool: {tool_call.function.name}({args})")

            if tool_call.function.name == "search_hr_documents":
                hits = rag.search(args["query"])
                sources = _merge_sources(sources, hits)
                if hits:
                    tool_result = "\n\n---\n\n".join(
                        f"[{h['filename']}]\n{h['text']}" for h in hits
                    )
                else:
                    tool_result = "Tidak ada dokumen relevan yang ditemukan."

            elif tool_call.function.name == "check_leave_balance":
                tool_used = True
                tool_result = await call_check_leave_balance(args["employee_id"])
                log.info(f"MCP check_leave_balance({args['employee_id']}) -> {tool_result}")

            else:
                tool_result = f"Tool {tool_call.function.name} tidak dikenal."
                log.warning(tool_result)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": tool_result,
                }
            )

    log.warning("Loop tool calling habis 5 iterasi tanpa jawaban final")
    return {
        "answer": "Maaf, saya tidak bisa menjawab pertanyaan ini. Silakan hubungi tim HR.",
        "sources": sources,
        "tool_used": tool_used,
    }
