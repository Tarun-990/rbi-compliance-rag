from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
QDRANT_LOCAL_PATH = BASE_DIR / "data" / "qdrant_db"

# Models (all free / open-source)
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "BAAI/bge-reranker-base"
LLM_MODEL = "openai/gpt-oss-120b"

# Qdrant settings
QDRANT_URL = os.getenv("QDRANT_URL") or None
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY") or None
COLLECTION_V0 = "rbi_baseline_v0"
COLLECTION_V1 = "rbi_semantic_v1"

# Chunking defaults
NAIVE_CHUNK_SIZE = 512
NAIVE_CHUNK_OVERLAP = 64