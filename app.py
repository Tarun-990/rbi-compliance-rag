import time
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import BASE_DIR
from src.retriever import RBIRetriever
from src.generator import generate_answer

RESULTS_DIR = BASE_DIR / "eval" / "results"

MODE_LABELS = {
    "v0": "v0 — Baseline (Fixed Chunks + Dense)",
    "v1": "v1 — Header-Aware Chunks + Dense",
    "v2": "v2 — Hybrid (Dense + BM25 + RRF)",
    "v3": "v3 — Hybrid + Cross-Encoder Reranker",
}

METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]

st.set_page_config(
    page_title="RBI Compliance RAG",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 RBI Compliance RAG Pipeline")
st.caption("Iterative RAG evaluation across 45 golden questions: Baseline → Header-Aware → Hybrid (BM25 + RRF) → Cross-Encoder Reranking")


@st.cache_resource(show_spinner="Loading retriever & vector index...")
def load_retriever(mode: str) -> RBIRetriever:
    return RBIRetriever(mode=mode)


@st.cache_data
def load_eval_results() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load results_v*.csv files and return (summary_df, combined_raw_df)."""
    summary_rows = []
    raw_frames = []

    for mode in ["v0", "v1", "v2", "v3"]:
        csv_path = RESULTS_DIR / f"results_{mode}.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        df["mode"] = mode
        raw_frames.append(df)

        row = {"Mode": MODE_LABELS[mode], "mode_key": mode}
        for m in METRICS:
            if m in df.columns:
                row[m] = round(df[m].mean(), 4)
        if "latency_ms" in df.columns:
            row["latency_ms"] = round(df["latency_ms"].mean(), 1)
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    combined_df = pd.concat(raw_frames, ignore_index=True) if raw_frames else pd.DataFrame()
    return summary_df, combined_df


tab_qa, tab_eval = st.tabs(["💬 Live Q&A", "📊 Evaluation Dashboard"])

# ──────────────────────────────────────────
# TAB 1: LIVE Q&A
# ──────────────────────────────────────────
with tab_qa:
    col_cfg1, col_cfg2 = st.columns([3, 1])
    with col_cfg1:
        selected_mode = st.selectbox(
            "Retrieval Pipeline Mode",
            options=list(MODE_LABELS.keys()),
            format_func=lambda k: MODE_LABELS[k],
            index=3,  # default to v3
        )
    with col_cfg2:
        top_k = st.slider("Top-K Chunks", min_value=3, max_value=10, value=5)

    query = st.text_input(
        "Ask an RBI compliance question",
        placeholder="e.g., What are the KYC periodic updation norms for low-risk customers?",
    )

    if st.button("Ask", type="primary", disabled=not query.strip()):
        retriever = load_retriever(selected_mode)
        t0 = time.perf_counter()
        with st.spinner("Retrieving relevant RBI clauses and generating answer..."):
            docs = retriever.retrieve(query.strip(), top_k=top_k)
            answer = generate_answer(query.strip(), docs)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        st.markdown("### Answer")
        st.write(answer)
        st.caption(f"Mode: `{selected_mode}` | Top-K: `{top_k}` | End-to-end latency: **{elapsed_ms:.0f} ms**")

        st.markdown("### Retrieved Context Chunks")
        for idx, doc in enumerate(docs, start=1):
            meta = doc.get("metadata", {})
            doc_name = meta.get("doc_name", meta.get("source_file", "Unknown document"))
            score = doc.get("score", 0.0)
            with st.expander(f"#{idx} — {doc_name} (score: {score:.4f})"):
                st.write(doc.get("text", ""))
                if meta:
                    st.json(meta)

# ──────────────────────────────────────────
# TAB 2: EVALUATION DASHBOARD
# ──────────────────────────────────────────
with tab_eval:
    summary_df, combined_df = load_eval_results()

    if summary_df.empty:
        st.warning(f"No evaluation CSVs found in `{RESULTS_DIR}`. Run `python -m eval.run_ragas --mode v0` first.")
    else:
        st.markdown("### RAGAS Scorecard Summary")
        display_cols = ["Mode"] + [m for m in METRICS if m in summary_df.columns] + (
            ["latency_ms"] if "latency_ms" in summary_df.columns else []
        )
        st.dataframe(
            summary_df[display_cols].rename(
                columns={
                    "faithfulness": "Faithfulness",
                    "answer_relevancy": "Answer Relevancy",
                    "context_precision": "Context Precision",
                    "context_recall": "Context Recall",
                    "latency_ms": "Avg Latency (ms)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Charts
        chart_col1, chart_col2 = st.columns(2)

        with chart_col1:
            st.markdown("### Quality Metrics by Version")
            metric_cols = [m for m in METRICS if m in summary_df.columns]
            chart_df = summary_df.set_index("mode_key")[metric_cols]
            st.bar_chart(chart_df)

        with chart_col2:
            if "latency_ms" in summary_df.columns:
                st.markdown("### Average Latency (ms)")
                lat_df = summary_df.set_index("mode_key")[["latency_ms"]]
                st.bar_chart(lat_df)

        # Key takeaways
        st.markdown("### Key Engineering Takeaways")
        st.markdown(
            """
- **Context Precision peaked at `v3` (`0.7503`)**, gaining **+9.48 pts over `v0`** and **+10.37 pts over `v2`** thanks to Cross-Encoder reranking.
- **Monotonic improvement from `v1_tuned → v2 → v3`** across all four RAGAS quality metrics after fixing chunk granularity (`87` mega-chunks → `414` header-aware chunks).
- **Production trade-off:** `v2` (Hybrid BM25 + RRF) offers the best speed/quality balance (**4.27s**), while `v3` delivers the highest precision (**16.22s** on CPU reranking).
            """
        )

        # Per-question inspector
        st.markdown("### Per-Question Result Inspector")
        inspect_mode = st.selectbox(
            "Select version to inspect",
            options=summary_df["mode_key"].tolist(),
            format_func=lambda k: MODE_LABELS[k],
            key="inspect_mode",
        )
        filtered = combined_df[combined_df["mode"] == inspect_mode]
        st.dataframe(filtered, use_container_width=True, hide_index=True)