from __future__ import annotations

import argparse
from pathlib import Path

from rag_assistant.config import (
    INDEX_DIR,
    IndexBuildConfig,
    RAGConfig,
    FALLBACK,
)
from rag_assistant.embeddings import load_embedder, embed_query
from rag_assistant.index_store import (
    load_faiss,
    load_meta_jsonl,
    load_config,
    validate_config,
)
from rag_assistant.retrieval import search, build_context
from rag_assistant.rag import generate_answer, clean_answer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Ask questions over a local FAISS index (RAG)."
    )
    p.add_argument("question", type=str, help="Question to ask.")
    p.add_argument(
        "--index-dir",
        type=str,
        default=str(INDEX_DIR),
        help="Index directory containing index.faiss/meta.jsonl/config.json",
    )
    p.add_argument(
        "--k", type=int, default=RAGConfig().top_k, help="Top-k chunks to retrieve."
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=RAGConfig().sim_threshold,
        help="Similarity threshold below which we return fallback.",
    )
    p.add_argument(
        "--model",
        type=str,
        default=RAGConfig().ollama_model,
        help="Ollama model name (must be pulled already).",
    )
    p.add_argument(
        "--temperature",
        type=float,
        default=RAGConfig().temperature,
        help="Generation temperature.",
    )
    p.add_argument(
        "--max-context-chars",
        type=int,
        default=RAGConfig().max_context_chars,
        help="Max characters of retrieved context to include.",
    )
    p.add_argument(
        "--show-sources",
        action="store_true",
        help="Print retrieved chunk IDs and scores.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    index_dir = Path(args.index_dir)

    index = load_faiss(index_dir / "index.faiss")
    meta = load_meta_jsonl(index_dir / "meta.jsonl")
    saved_cfg = load_config(index_dir / "config.json")

    current_cfg = {
        "embed_model": IndexBuildConfig().embed_model,
        "normalized_embeddings": IndexBuildConfig().normalize_embeddings,
        "faiss_index": "IndexFlatIP",
        "chunk_size": IndexBuildConfig().chunk_size,
        "chunk_overlap": IndexBuildConfig().chunk_overlap,
    }
    validate_config(saved_cfg, current_cfg)

    embedder = load_embedder(current_cfg["embed_model"])
    q_vec = embed_query(
        embedder, args.question, normalize=current_cfg["normalized_embeddings"]
    )

    results = search(index, meta, q_vec, k=args.k)

    if not results:
        print(FALLBACK)
        return

    top_score = results[0][0]
    if args.show_sources:
        print("Top retrieved chunks:")
        for score, rec in results:
            print(f"  score={score:.3f}  {rec['chunk_id']}")
        print()

    if top_score < args.threshold:
        print(FALLBACK)
        return

    context = build_context(results, max_chars=args.max_context_chars)
    raw = generate_answer(
        question=args.question,
        context=context,
        model=args.model,
        temperature=args.temperature,
    )
    answer = clean_answer(raw)
    print(answer)


if __name__ == "__main__":
    main()
