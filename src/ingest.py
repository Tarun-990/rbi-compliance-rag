import argparse
import json
import re
from pathlib import Path
from typing import List, Dict

import pymupdf4llm
from tqdm import tqdm
from llama_index.core import Document, StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter, MarkdownNodeParser
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DIR,
    QDRANT_LOCAL_PATH,
    QDRANT_URL,
    QDRANT_API_KEY,
    EMBEDDING_MODEL,
    COLLECTION_V0,
    COLLECTION_V1,
    NAIVE_CHUNK_SIZE,
    NAIVE_CHUNK_OVERLAP,
)


def infer_metadata(pdf_path: Path) -> Dict[str, str]:
    """Extract lightweight regulatory metadata from the filename."""
    name = pdf_path.stem.replace("_", " ").replace("-", " ")
    lower = name.lower()

    if "non banking finance" in lower or "nbfc" in lower:
        entity_type = "NBFC"
    elif "asset reconstruction" in lower or "arc" in lower:
        entity_type = "Asset Reconstruction Company"
    elif "credit information" in lower or "cic" in lower:
        entity_type = "Credit Information Company"
    elif "all india finance" in lower or "aifi" in lower:
        entity_type = "AIFI"
    elif "small finance" in lower or "sfb" in lower:
        entity_type = "Small Finance Bank"
    elif "payments bank" in lower:
        entity_type = "Payments Bank"
    elif "local area bank" in lower:
        entity_type = "Local Area Bank"
    elif "commercial bank" in lower:
        entity_type = "Commercial Bank"
    else:
        entity_type = "General / All Regulated Entities"

    year_match = re.search(r"(20\d{2})", name)
    year = year_match.group(1) if year_match else "Unknown"

    return {
        "doc_name": pdf_path.stem,
        "source_file": pdf_path.name,
        "entity_type": entity_type,
        "year": year,
    }

def parse_pdfs_to_markdown(raw_dir: Path) -> List[Document]:
    """Convert all PDFs in raw_dir to Markdown Documents preserving tables & headers."""
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {raw_dir}. Add your 10-12 RBI PDFs first.")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    documents: List[Document] = []

    for pdf_path in tqdm(pdf_files, desc="Parsing RBI PDFs"):
        md_text = pymupdf4llm.to_markdown(str(pdf_path))
        metadata = infer_metadata(pdf_path)

        # Save markdown copy for inspection & debugging
        md_out = PROCESSED_DIR / f"{pdf_path.stem}.md"
        md_out.write_text(md_text, encoding="utf-8")

        documents.append(Document(text=md_text, metadata=metadata))

    return documents


def get_qdrant_client() -> QdrantClient:
    if QDRANT_URL and QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    QDRANT_LOCAL_PATH.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(QDRANT_LOCAL_PATH))


def build_index(mode: str = "v0") -> None:
    docs = parse_pdfs_to_markdown(RAW_DATA_DIR)
    embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)

    if mode == "v0":
        parser = SentenceSplitter(
            chunk_size=NAIVE_CHUNK_SIZE,
            chunk_overlap=NAIVE_CHUNK_OVERLAP,
        )
        collection_name = COLLECTION_V0
    elif mode == "v1":
        # Header-aware Markdown chunking keeps clauses & tables intact
        parser = MarkdownNodeParser()
        collection_name = COLLECTION_V1
    else:
        raise ValueError("mode must be 'v0' or 'v1'")

    nodes = parser.get_nodes_from_documents(docs)
    print(f"[{mode}] Created {len(nodes)} chunks from {len(docs)} PDFs.")

    # Save chunks for BM25 sparse retrieval & inspection
    bm25_path = PROCESSED_DIR / f"chunks_{mode}.json"
    bm25_records = [
        {
            "node_id": n.node_id,
            "text": n.get_content(),
            "metadata": n.metadata,
        }
        for n in nodes
    ]
    bm25_path.write_text(json.dumps(bm25_records, indent=2), encoding="utf-8")
    print(f"[{mode}] Saved BM25 corpus to {bm25_path}")

    # Index into Qdrant
    client = get_qdrant_client()
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex(
        nodes=nodes,
        storage_context=storage_context,
        embed_model=embed_model,
        show_progress=True,
    )
    print(f"[{mode}] Indexed {len(nodes)} nodes into Qdrant collection '{collection_name}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest RBI PDFs into Qdrant + BM25 JSON.")
    parser.add_argument("--mode", choices=["v0", "v1"], default="v0")
    args = parser.parse_args()
    build_index(args.mode)