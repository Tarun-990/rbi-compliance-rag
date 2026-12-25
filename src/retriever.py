import json
from typing import List, Dict, Any

from llama_index.core import VectorStoreIndex
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.config import (
    PROCESSED_DIR,
    QDRANT_LOCAL_PATH,
    QDRANT_URL,
    QDRANT_API_KEY,
    EMBEDDING_MODEL,
    RERANKER_MODEL,
)


def get_qdrant_client() -> QdrantClient:
    if QDRANT_URL and QDRANT_API_KEY:
        return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
    return QdrantClient(path=str(QDRANT_LOCAL_PATH))


def rrf_fusion(
    dense_hits: List[Dict[str, Any]],
    sparse_hits: List[Dict[str, Any]],
    k: int = 60,
    top_n: int = 20,
) -> List[Dict[str, Any]]:
    """Combine dense and sparse rankings using Reciprocal Rank Fusion."""
    scores: Dict[str, float] = {}
    items: Dict[str, Dict[str, Any]] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        nid = str(hit["node_id"])
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)
        items[nid] = hit

    for rank, hit in enumerate(sparse_hits, start=1):
        nid = str(hit["node_id"])
        scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)
        items[nid] = hit

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    results = []
    for nid, score in ranked:
        doc = dict(items[nid])
        doc["score"] = round(score, 5)
        results.append(doc)
    return results


class RBIRetriever:
    def __init__(self, mode: str = "v0"):
        """
        mode:
        - v0: Baseline fixed-size chunks + Dense only
        - v1: Semantic/header chunks + Dense only
        - v2: Semantic/header chunks + Hybrid (Dense + BM25 + RRF)
        - v3: Semantic/header chunks + Hybrid + Cross-Encoder Reranker
        """
        self.mode = mode
        self.collection_name = "rbi_baseline_v0" if mode == "v0" else "rbi_semantic_v1"
        chunk_version = "v0" if mode == "v0" else "v1"

        self.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
        self.client = get_qdrant_client()

        # v0 uses LlamaIndex VectorStoreIndex; v1/v2/v3 query Qdrant directly
        # to match the clean payloads written by ingest_v1.py
        self.dense_retriever = None
        if mode == "v0":
            vector_store = QdrantVectorStore(
                client=self.client, collection_name=self.collection_name
            )
            index = VectorStoreIndex.from_vector_store(
                vector_store=vector_store,
                embed_model=self.embed_model,
            )
            self.dense_retriever = index.as_retriever(similarity_top_k=20)

        # Load BM25 index if using hybrid (v2 / v3)
        self.bm25 = None
        self.chunks = []
        if mode in ("v2", "v3"):
            chunks_path = PROCESSED_DIR / f"chunks_{chunk_version}.json"
            self.chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            tokenized = [c["text"].lower().split() for c in self.chunks]
            self.bm25 = BM25Okapi(tokenized)

        # Load Cross-Encoder reranker if v3
        self.reranker = None
        if mode == "v3":
            self.reranker = CrossEncoder(RERANKER_MODEL)

    def _dense_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        if self.mode == "v0":
            nodes = self.dense_retriever.retrieve(query)[:top_k]
            return [
                {
                    "node_id": str(n.node.node_id),
                    "text": n.node.get_content(),
                    "metadata": n.node.metadata,
                    "score": float(n.score or 0.0),
                }
                for n in nodes
            ]

        query_vec = self.embed_model.get_query_embedding(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
        )
        return [
            {
                "node_id": str(pt.id),
                "text": pt.payload.get("text", ""),
                "metadata": pt.payload.get("metadata", {}),
                "score": float(pt.score or 0.0),
            }
            for pt in response.points
        ]

    def _bm25_search(self, query: str, top_k: int = 20) -> List[Dict[str, Any]]:
        scores = self.bm25.get_scores(query.lower().split())
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [
            {
                "node_id": str(self.chunks[i].get("node_id", self.chunks[i].get("id"))),
                "text": self.chunks[i]["text"],
                "metadata": self.chunks[i]["metadata"],
                "score": float(scores[i]),
            }
            for i in top_indices
        ]

    def retrieve(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if self.mode in ("v0", "v1"):
            return self._dense_search(query, top_k=top_k)

        dense_hits = self._dense_search(query, top_k=20)
        sparse_hits = self._bm25_search(query, top_k=20)
        fused = rrf_fusion(dense_hits, sparse_hits, top_n=20)

        if self.mode == "v2":
            return fused[:top_k]

        # v3: Cross-Encoder Reranking (top-20 -> top-k)
        pairs = [(query, doc["text"]) for doc in fused]
        rerank_scores = self.reranker.predict(pairs)
        for doc, r_score in zip(fused, rerank_scores):
            doc["score"] = float(r_score)

        fused.sort(key=lambda x: x["score"], reverse=True)
        return fused[:top_k]