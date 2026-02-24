from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer


def load_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def embed_texts(
    embedder: SentenceTransformer, texts: list[str], normalize: bool = True
) -> np.ndarray:
    emb = embedder.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return emb.astype(np.float32)


def embed_query(
    embedder: SentenceTransformer, query: str, normalize: bool = True
) -> np.ndarray:
    q = embedder.encode([query], convert_to_numpy=True, normalize_embeddings=normalize)
    return q.astype(np.float32)
