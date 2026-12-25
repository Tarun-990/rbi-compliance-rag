import os
import time
from typing import List, Dict, Any
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

SYSTEM_PROMPT = """You are an RBI Regulatory Compliance Copilot.
Answer the user's question using ONLY the provided regulatory context chunks.

Rules:
1. Cite the source document in brackets after each key claim, e.g. [rbi_kyc_master_direction_2016].
2. Be precise with thresholds, dates, percentages, and entity types (NBFC, Commercial Bank, SFB, Payments Bank, etc.).
3. If the provided context does NOT contain enough information to answer the question, respond clearly: "I cannot answer this based on the provided RBI regulatory documents." Do NOT guess or use outside knowledge.
4. Keep answers concise, structured, and audit-ready."""


def generate_answer(query: str, contexts: List[Dict[str, Any]], max_retries: int = 5) -> str:
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    context_block = "\n\n---\n\n".join(
        f"[Source: {c['metadata'].get('doc_name', 'unknown')} | "
        f"Entity: {c['metadata'].get('entity_type', 'General')}]\n{c['text'][:1500]}"
        for c in contexts
    )

    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=f"Context:\n{context_block}\n\nQuestion: {query}",
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.0,
                ),
            )
            return resp.text.strip()
        except Exception as e:
            wait = 15 * (attempt + 1)
            print(f"Gemini error (attempt {attempt + 1}/{max_retries}): {e}. Sleeping {wait}s...")
            time.sleep(wait)

    raise RuntimeError("Exceeded max retries calling Gemini API.")