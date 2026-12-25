import json
import random
import time
from collections import defaultdict
from pathlib import Path

from groq import Groq
from tqdm import tqdm

from src.config import BASE_DIR, PROCESSED_DIR, LLM_MODEL

CHUNKS_PATH = PROCESSED_DIR / "chunks_v0.json"
OUTPUT_PATH = BASE_DIR / "eval" / "golden_set.json"

# 5 out-of-scope traps to test Faithfulness & clean abstention
UNANSWERABLE_TRAPS = [
    {
        "type": "unanswerable",
        "question": "What is the SEBI penalty for insider trading violations by mutual fund managers?",
        "ground_truth": "I cannot answer this based on the provided RBI regulatory documents, as SEBI insider trading penalties are outside the scope of this corpus.",
        "source_doc": "OUT_OF_SCOPE",
    },
    {
        "type": "unanswerable",
        "question": "What is the US Federal Reserve's current Reserve Requirement Ratio for commercial banks?",
        "ground_truth": "I cannot answer this based on the provided RBI regulatory documents, as US Federal Reserve requirements are outside the scope of this corpus.",
        "source_doc": "OUT_OF_SCOPE",
    },
    {
        "type": "unanswerable",
        "question": "What are the income tax slab rates under India's New Tax Regime for FY 2026-27?",
        "ground_truth": "I cannot answer this based on the provided RBI regulatory documents, as income tax slab rates are governed by tax laws outside this corpus.",
        "source_doc": "OUT_OF_SCOPE",
    },
    {
        "type": "unanswerable",
        "question": "What is the minimum capital requirement under the EU GDPR for a data protection officer?",
        "ground_truth": "I cannot answer this based on the provided RBI regulatory documents, as EU GDPR rules are outside the scope of this corpus.",
        "source_doc": "OUT_OF_SCOPE",
    },
    {
        "type": "unanswerable",
        "question": "What is the maximum LTV ratio allowed by the RBI for gold loans to agriculture farmers in 2026?",
        "ground_truth": "I cannot answer this based on the provided RBI regulatory documents if it is not explicitly stated in the indexed PDFs.",
        "source_doc": "OUT_OF_SCOPE",
    },
]

SYSTEM_PROMPT = """You are an expert RBI banking compliance auditor creating a strict RAG evaluation benchmark.
Given ONE text chunk from an RBI regulatory PDF, generate exactly 1 high-quality Question & Answer pair grounded STRICTLY in that chunk.

Rules:
1. Choose one question type: "exact_lookup" (specific threshold, days, percentage, amount, or clause number), "conceptual" (paraphrased rule/obligation), or "multi_clause" (combining two conditions in the chunk).
2. The question must be self-contained (mention the entity or topic like 'Small Finance Banks' or 'KYC' if clear from the document name).
3. The ground_truth must be concise, factual, and 100% supported by the chunk—do NOT invent facts.
4. If the chunk is just a table of contents, cover page, header/footer, or gibberish OCR, return {"skip": true}.

Return ONLY valid JSON:
{"type": "exact_lookup", "question": "...", "ground_truth": "..."}"""


def sample_chunks(chunks, target_count=45, seed=42):
    """Sample substantial chunks evenly across all PDFs."""
    rng = random.Random(seed)
    by_doc = defaultdict(list)

    for c in chunks:
        text = c.get("text", "").strip()
        if len(text) < 450:
            continue
        doc_name = c.get("metadata", {}).get("doc_name", "unknown")
        by_doc[doc_name].append(c)

    selected = []
    doc_names = list(by_doc.keys())
    rng.shuffle(doc_names)
    for d in doc_names:
        rng.shuffle(by_doc[d])

    # Round-robin across documents for balanced domain coverage
    idx = 0
    while len(selected) < target_count:
        added_any = False
        for d in doc_names:
            if len(selected) >= target_count:
                break
            if idx < len(by_doc[d]):
                selected.append(by_doc[d][idx])
                added_any = True
        if not added_any:
            break
        idx += 1

    return selected


def main():
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError(f"Missing {CHUNKS_PATH}. Run Step 1 ingestion first.")

    chunks = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
    # Over-sample slightly (55) so skips still leave ~40-45 answerable Qs
    candidates = sample_chunks(chunks, target_count=55)

    client = Groq()
    golden_set = []
    q_num = 1

    for chunk in tqdm(candidates, desc="Drafting golden Q&A pairs"):
        if len(golden_set) >= 40:
            break

        doc_name = chunk.get("metadata", {}).get("doc_name", "unknown")
        text = chunk["text"][:3500]  # keep prompt compact & fast

        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                temperature=0.2,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": f"Document: {doc_name}\n\nChunk:\n{text}"},
                ],
            )
            data = json.loads(resp.choices[0].message.content)
            if data.get("skip"):
                continue

            golden_set.append({
                "id": f"q{q_num:02d}",
                "type": data.get("type", "conceptual"),
                "question": data["question"].strip(),
                "ground_truth": data["ground_truth"].strip(),
                "source_doc": doc_name,
            })
            q_num += 1
            time.sleep(0.5)  # gentle pacing for Groq free tier
        except Exception as e:
            print(f"Skipping chunk from {doc_name}: {e}")
            continue

    # Add 5 out-of-scope traps -> total ~45 questions
    for trap in UNANSWERABLE_TRAPS:
        golden_set.append({"id": f"q{q_num:02d}", **trap})
        q_num += 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(golden_set, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved {len(golden_set)} questions to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()