from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = DATA_DIR / "raw_docs"
INDEX_DIR = DATA_DIR / "index"


@dataclass(frozen=True)
class IndexBuildConfig:
    chunk_size: int = 1000
    chunk_overlap: int = 200
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    normalize_embeddings: bool = True
    faiss_index: str = "IndexFlatIP"


@dataclass(frozen=True)
class RAGConfig:
    top_k: int = 5
    sim_threshold: float = 0.25
    ollama_model: str = "llama3.2"
    temperature: float = 0.2
    max_context_chars: int = 8000


FALLBACK = "I don't know based on the provided documents."
