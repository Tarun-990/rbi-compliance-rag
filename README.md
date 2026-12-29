# 🏦 RBI Compliance RAG Assistant

An AI-powered research assistant that reads official **Reserve Bank of India (RBI) regulatory circulars** and answers compliance questions with **verified source citations**—refusing to guess when an answer isn't in the documents.

> **Why this matters:** In banking and compliance, a confident AI hallucination (making up a rule that doesn't exist) is unacceptable. This project uses **Retrieval-Augmented Generation (RAG)**—meaning the AI first *finds* the exact RBI clauses in a curated knowledge base, and only *then* writes an answer strictly from what it found.

---

## ✨ What This Project Does

1. **Answers RBI Compliance Questions with Citations:** Ask a question in plain English and get a clear answer pointing directly to the exact RBI circular(s) it came from.
2. **Refuses to Hallucinate:** If the answer isn't supported by the uploaded RBI documents, the system explicitly responds: *"I cannot answer this based on the provided RBI regulatory documents."*
3. **Interactive Web Dashboard (`app.py`):** Includes a live Q&A chat tab (where you can inspect the exact source text the AI read) and an Evaluation Dashboard comparing all 4 versions of the system.
4. **Scientific, 4-Stage Benchmarking:** Instead of stopping at a basic prototype, the system was built and tested across **4 progressive versions (`v0` → `v3`)** on a 45-question golden evaluation set to measure what actually improved accuracy—and at what speed cost.

---

## 📊 Why These Metrics Matter (Plain-English Guide)

To know if an AI compliance assistant is actually trustworthy, we score every version on **4 quality metrics** (using the **RAGAS** evaluation framework, scored from `0.0` to `1.0`) plus **response speed**:

| Metric | Plain-English Meaning | Why It Matters for Compliance |
| :--- | :--- | :--- |
| **Faithfulness** | *Did the AI stick strictly to the retrieved documents without making things up?* | Prevents fabricated rules or legal advice. Higher = more trustworthy. |
| **Answer Relevancy** | *Did the AI actually answer the question asked, without fluff?* | Ensures clear, direct responses for analysts. |
| **Context Precision** | *Of the document snippets fetched, how many were actually useful and ranked at the top?* | Less noise = cleaner, sharper answers. |
| **Context Recall** | *Did the search engine find ALL the information needed to answer the question?* | Prevents missing a critical clause or exception. |
| **Avg Latency** | *How long does the user wait for an answer (in milliseconds)?* | Measures real-world usability (speed vs. accuracy trade-off). |

---

## 🧪 How the System Evolved (`v0` → `v3`)

| Version | What Changed | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`v0` — Baseline** | Fixed-size chunking + semantic vector search | 0.8202 | **0.8432** | 0.6555 | **0.9333** | 5,418.1 ms |
| **`v1_raw` — Naive Semantic** | Default semantic splitter (produced only 87 giant chunks) | 0.4356 | 0.2367 | 0.4807 | 0.8444 | 4,091.5 ms |
| **`v1_tuned` — Header-Aware** | Respects Markdown headings + 1024-char cap (414 chunks) | 0.7615 | 0.5843 | 0.6202 | 0.8222 | **2,811.3 ms** |
| **`v2` — Hybrid Search** | Combines **Vector Search (meaning)** + **BM25 (exact keywords)** via RRF | 0.7907 | 0.6430 | 0.6466 | 0.8889 | 4,266.8 ms |
| **`v3` — Hybrid + Reranker** | Adds a **Cross-Encoder Reranker** to re-score the top 20 candidates down to the best 5 | **0.8111** | **0.6466** | **0.7503** | **0.9111** | 16,219.9 ms |

### Key Lessons & Real-World Trade-Offs
* **Bigger chunks aren't better (`v1_raw` → `v1_tuned`):** Initially, automatic semantic splitting grouped 16 full RBI PDFs into just **87 massive chunks**. Flooding the AI with too much irrelevant text caused Faithfulness to crash (`0.82 → 0.44`). Fixing chunk granularity to **414 focused, header-aware chunks** immediately recovered **+32.6 pts in Faithfulness** and **+34.8 pts in Answer Relevancy**—while cutting latency nearly in half vs. `v0`.
* **Meaning + Keywords beats meaning alone (`v1_tuned` → `v2`):** Legal text is full of exact acronyms (`KYC`, `CCO`, `NBFC`) and thresholds. Adding **BM25 keyword search** alongside vector search lifted **Context Recall by +6.7 pts** (`0.8222 → 0.8889`).
* **Reranking delivers peak precision at a speed cost (`v2` → `v3`):** Adding a Cross-Encoder Reranker boosted **Context Precision to `0.7503`** (**+9.5 pts over `v0`**, **+10.4 pts over `v2`**). However, running the reranker on CPU pushed latency from **4.3s → 16.2s**.
  * *Production takeaway:* Use **`v2`** for fast everyday Q&A, and **`v3`** (or a GPU-accelerated reranker) for high-stakes compliance checks where precision matters most.

---
### Architecture
<img width="3608" height="4324" alt="tarun-990-rbi-compliance-rag-diagram" src="https://github.com/user-attachments/assets/e4b19963-1254-49c0-aca2-3e02a12d113c" />

### 💬 Live Q&A with Source Citations (v2 — Hybrid Search)
<img width="1920" height="1729" alt="screencapture-192-168-31-2-8501-2026-12-29-12_53_42" src="https://github.com/user-attachments/assets/f3545e55-4403-4065-8a65-e392a180d98b" />
Answering the Chief Compliance Officer (CCO) tenure question with exact regulatory citations and expandable retrieved context chunks.



### 📊 RAGAS Quality Metrics Across Pipeline Versions (v0 → v3)
<img width="1094" height="700" alt="2026-12-29T12-56_chart" src="https://github.com/user-attachments/assets/6ee84350-8ea6-4913-80dc-dab6e1c94094" />
Stacked comparison of Faithfulness, Context Recall, Context Precision, and Answer Relevancy across all 45 golden questions.



### ⚡ Average Response Latency Trade-off (ms)
<img width="1094" height="700" alt="2026-12-29T12-59_chart" src="https://github.com/user-attachments/assets/721aecd2-0c60-4433-a42e-d15919e9b0d0" />
End-to-end latency comparison showing v1 as the fastest (2.8s), v2 as the best balance (4.3s), and v3 at 16.2s due to CPU cross-encoder reranking.


## 🛠️ Tech Stack

* **LLM Generation & Evaluation Judge:** Google Gemini (`gemini-3.5-flash-lite`)
* **Embeddings:** `BAAI/bge-small-en-v1.5` (Hugging Face)
* **Vector Database:** Qdrant (local mode)
* **Keyword Search:** BM25 + Reciprocal Rank Fusion (RRF)
* **Reranker:** Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
* **Evaluation Framework:** RAGAS
* **Chunking & Parsing:** LlamaIndex (`MarkdownNodeParser` + `SentenceSplitter`)
* **Frontend Dashboard:** Streamlit


## 📂 Project Structure

```text
rbi-compliance-rag/
├── app.py                   # Streamlit web app (Live Q&A + Evaluation Dashboard)
├── data/
│   └── processed/           # Cached Markdown documents & chunk JSONs (v0, v1)
├── eval/
│   ├── golden_set.json      # 45 curated RBI compliance Q&A pairs
│   ├── run_ragas.py         # Automated evaluation script (--mode v0|v1|v2|v3)
│   └── results/             # Saved RAGAS CSVs (results_v0.csv .. results_v3.csv)
├── qdrant_db/               # Local Qdrant vector database collections
└── src/
    ├── config.py            # Shared paths and model settings
    ├── ingest.py            # v0 fixed-size chunking & indexing
    ├── ingest_v1.py         # v1 header-aware chunking & indexing (414 chunks)
    ├── retriever.py         # Unified retriever supporting v0, v1, v2, and v3
    └── generator.py         # Grounded Gemini answer generation with citations
```

---

## 🚀 Quickstart

### 1. Clone & install dependencies
```bash
git clone https://github.com/Tarun-990/rbi-compliance-rag.git
cd rbi-compliance-rag
python -m venv venv
venv\Scripts\activate   # On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your Gemini API key
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_api_key_here
```

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```

### 4. (Optional) Re-run evaluations
```bash
python -m eval.run_ragas --mode v0
python -m eval.run_ragas --mode v1
python -m eval.run_ragas --mode v2
python -m eval.run_ragas --mode v3
```

---

## 📸 Sample Output

> **Q:** *What is the minimum tenure for the appointment of the Chief Compliance Officer (CCO)?*
>
> **A:** *Based on the provided RBI regulatory documents, the Chief Compliance Officer (CCO) shall ordinarily be appointed or designated for a fixed tenure of not less than three years and shall be eligible for reappointment.*
>
> **Sources:** `rbi_asset_reconstruction_companies___2nd_amendment_2026`, `rbi_credit_information_companies_2026`, `rbi_all_india_finance_institutions_miscellaneous_2026`, `rbi_small_finance_banks_governance_2nd_amendment_2025`
---

