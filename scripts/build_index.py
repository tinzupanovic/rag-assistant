from __future__ import annotations

import argparse
from pathlib import Path

import faiss
import numpy as np
from tqdm.auto import tqdm

from rag_assistant.config import DOCS_DIR, INDEX_DIR, IndexBuildConfig
from rag_assistant.ingest import list_files, read_text, normalize_text
from rag_assistant.chunking import chunk_text
from rag_assistant.embeddings import load_embedder
from rag_assistant.index_store import save_faiss, save_meta_jsonl, save_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build FAISS index from local .md/.txt documents."
    )
    p.add_argument(
        "--docs-dir",
        type=str,
        default=str(DOCS_DIR),
        help="Folder containing .md/.txt documents (default: data/raw_docs).",
    )
    p.add_argument(
        "--index-dir",
        type=str,
        default=str(INDEX_DIR),
        help="Folder to write index files (default: data/index).",
    )
    p.add_argument("--chunk-size", type=int, default=IndexBuildConfig().chunk_size)
    p.add_argument(
        "--chunk-overlap", type=int, default=IndexBuildConfig().chunk_overlap
    )
    p.add_argument("--embed-model", type=str, default=IndexBuildConfig().embed_model)
    p.add_argument(
        "--no-normalize",
        action="store_true",
        help="Do not L2-normalize embeddings (default: normalize).",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Embedding batch size passed to the embedder (default: 64).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    docs_dir = Path(args.docs_dir).resolve()
    index_dir = Path(args.index_dir).resolve()
    index_dir.mkdir(parents=True, exist_ok=True)

    cfg = IndexBuildConfig(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embed_model=args.embed_model,
        normalize_embeddings=not args.no_normalize,
        faiss_index="IndexFlatIP",
    )

    files = list_files(docs_dir)
    if not files:
        raise FileNotFoundError(f"No .md/.txt files found under: {docs_dir}")

    meta: list[dict] = []
    for path in tqdm(files, desc="ingest"):
        raw = read_text(path)
        txt = normalize_text(raw)

        try:
            rel = path.resolve().relative_to(docs_dir).as_posix()
        except ValueError:
            rel = path.name

        for i, (start, end, chunk) in enumerate(
            chunk_text(txt, cfg.chunk_size, cfg.chunk_overlap)
        ):
            meta.append(
                {
                    "chunk_id": f"{rel}::chunk_{i:05d}",
                    "source_path": rel,
                    "start_char": start,
                    "end_char": end,
                    "text": chunk,
                }
            )

    if not meta:
        raise RuntimeError(
            "No chunks were produced. Check your documents and chunking settings."
        )

    embedder = load_embedder(cfg.embed_model)
    texts = [m["text"] for m in meta]

    emb = embedder.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=cfg.normalize_embeddings,
    ).astype(np.float32)

    if emb.ndim != 2:
        raise RuntimeError(f"Expected 2D embeddings array, got shape {emb.shape}")

    dim = emb.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    save_faiss(index, index_dir / "index.faiss")
    save_meta_jsonl(meta, index_dir / "meta.jsonl")

    config_dict = {
        "docs_dir": docs_dir.as_posix(),
        "chunk_size": cfg.chunk_size,
        "chunk_overlap": cfg.chunk_overlap,
        "embed_model": cfg.embed_model,
        "faiss_index": cfg.faiss_index,
        "normalized_embeddings": cfg.normalize_embeddings,
        "batch_size": int(args.batch_size),
        "num_files": len(files),
        "num_chunks": len(meta),
        "embedding_dim": int(dim),
    }
    save_config(config_dict, index_dir / "config.json")

    print(f"Indexed {len(files)} files into {len(meta)} chunks")
    print(f"Saved FAISS index + metadata to: {index_dir}")


if __name__ == "__main__":
    main()
