import json
from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import MarkdownNodeParser, SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import QDRANT_LOCAL_PATH

PROCESSED_DIR = Path("data/processed")
CHUNKS_OUT = PROCESSED_DIR / "chunks_v1.json"
QDRANT_PATH = str(QDRANT_LOCAL_PATH)  # matches your local Qdrant folder
COLLECTION_NAME = "rbi_semantic_v1"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def main():
    print(f"Loading embedding model: {EMBED_MODEL}...")
    embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

    md_files = sorted(PROCESSED_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No .md files found in {PROCESSED_DIR}")

    print(f"Found {len(md_files)} cached Markdown files. Running header-aware chunking...")

    docs = []
    for f in md_files:
        text = f.read_text(encoding="utf-8")
        docs.append(
            Document(
                text=text,
                metadata={"doc_name": f.stem, "source_file": f.name},
            )
        )

    # Step 1: Split along Markdown headings/sections first
    md_parser = MarkdownNodeParser()
    section_nodes = md_parser.get_nodes_from_documents(docs)

    # Step 2: Cap oversized sections into clean, overlapping clause-level chunks
    sub_splitter = SentenceSplitter(chunk_size=1024, chunk_overlap=150)
    nodes = sub_splitter.get_nodes_from_documents(
        [Document(text=n.get_content(), metadata=n.metadata) for n in section_nodes]
    )
    print(f"Created {len(nodes)} header-aware chunks (from {len(section_nodes)} sections).")

    chunks = []
    for idx, node in enumerate(nodes):
        chunks.append(
            {
                "id": idx,
                "node_id": str(idx),
                "text": node.get_content(),
                "metadata": node.metadata,
            }
        )

    # Save chunks for v2 (BM25 hybrid search)
    CHUNKS_OUT.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved chunks to {CHUNKS_OUT}")

    # Index into Qdrant collection: rbi_semantic_v1
    print(f"Embedding and indexing {len(chunks)} chunks into '{COLLECTION_NAME}'...")
    texts = [c["text"] for c in chunks]
    vectors = embed_model.get_text_embedding_batch(texts, show_progress=True)
    dim = len(vectors[0])

    client = QdrantClient(path=QDRANT_PATH)
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=c["id"],
            vector=vec,
            payload={"text": c["text"], "metadata": c["metadata"]},
        )
        for c, vec in zip(chunks, vectors)
    ]

    # Upload in batches
    batch_size = 100
    for i in range(0, len(points), batch_size):
        client.upsert(collection_name=COLLECTION_NAME, points=points[i : i + batch_size])

    print(f"Done! Indexed {len(points)} chunks into Qdrant collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()