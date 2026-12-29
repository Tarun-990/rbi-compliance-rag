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

> Requires Python 3.10+ and roughly 3 GB of free disk space for the model
> weights and the local vector store. No GPU required, though the `v3`
> reranker is noticeably faster on one.

### 1. Clone & install dependencies
```bash
git clone https://github.com/Tarun-990/rbi-compliance-rag.git
cd rbi-compliance-rag
python -m venv venv
venv\Scripts\activate   # On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add your API key
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_api_key_here
```

`GEMINI_API_KEY` is required — it powers both answer generation (`src/generator.py`)
and the RAGAS judge (`eval/run_ragas.py`).

Two optional keys:
- `GROQ_API_KEY` — only needed if you want to regenerate the golden set with
  `eval/build_golden_set.py`. The committed `eval/golden_set.json` already contains
  all 45 questions, so you can skip this.
- `QDRANT_URL` + `QDRANT_API_KEY` — set *both* to use a hosted Qdrant cluster
  instead of the local on-disk store. Leave them unset for local mode.

### 3. Build the vector indexes

**This step is required before the app will run.** The Qdrant store lives at
`data/qdrant_db/` and is gitignored, so a fresh clone has no index. The RBI
PDFs (`data/raw/`) and their parsed Markdown (`data/processed/`) *are* committed,
so you don't need to download anything.

Run both scripts from the **repository root**:

```bash
# v0 — fixed-size chunking (512 chars / 64 overlap, 469 chunks)
# Parses data/raw/*.pdf -> data/processed/*.md + chunks_v0.json
# Indexes into Qdrant collection `rbi_baseline_v0`
python -m src.ingest --mode v0

# v1, v2 and v3 — header-aware chunking (Markdown headings + 1024-char cap, 414 chunks)
# Reads the cached data/processed/*.md -> chunks_v1.json
# Indexes into Qdrant collection `rbi_semantic_v1`
python -m src.ingest_v1
```

Notes:
- **Run these from the repo root.** `src/ingest_v1.py` resolves `data/processed`
  relative to the current working directory.
- **Close the Streamlit app first.** Local Qdrant takes an exclusive lock on
  `data/qdrant_db/`, so ingestion will fail while the app is holding it open.
- The first run downloads the `BAAI/bge-small-en-v1.5` embedding model
  (~130 MB). The `v3` reranker (`BAAI/bge-reranker-base`, ~1.1 GB) downloads
  lazily the first time you select v3 in the app.
- `src/ingest.py --mode v0` re-parses all 16 PDFs with PyMuPDF, which takes a
  few minutes. `src/ingest_v1.py` skips parsing and only re-chunks, so it is much faster.

> ⚠️ **Do not run `python -m src.ingest --mode v1`.** That is the deliberately
> naive `v1_raw` experiment from the results table (`MarkdownNodeParser` alone,
> 87 oversized chunks). It writes to the *same* collection and the *same*
> `chunks_v1.json` as `src/ingest_v1.py`, so it will silently overwrite the
> tuned v1 index that v2 and v3 depend on. If you do run it to reproduce the
> `v1_raw` row, re-run `python -m src.ingest_v1` afterwards to restore the tuned index.

### 4. Launch the Streamlit app
```bash
streamlit run app.py
```

Use the mode selector to switch between v0–v3. Switching modes reloads the
retriever, and selecting v3 for the first time triggers the reranker download.

### 5. (Optional) Re-run evaluations

Each run makes roughly 90 Gemini calls (one generation and one judge pass per
question) and will take several minutes. `--mode v1` evaluates the **tuned**
header-aware index built in step 3.

```bash
python -m eval.run_ragas --mode v0
python -m eval.run_ragas --mode v1
python -m eval.run_ragas --mode v2
python -m eval.run_ragas --mode v3
```

Results are written to `eval/results/results_<mode>.csv`, which is what the
app's Evaluation Dashboard reads.

## License

The code in this repository is released under the [MIT License](LICENSE).

**The RBI circulars in `data/` are not covered by that license.** They are
official publications of the Reserve Bank of India, reproduced here for
research and evaluation purposes only, and remain subject to the RBI's
[Terms of Use](https://www.rbi.org.in/Scripts/term_cond.aspx). This project is
not affiliated with or endorsed by the Reserve Bank of India.

Nothing in this repository is legal, regulatory or compliance advice.


