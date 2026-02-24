from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from rag_assistant.config import INDEX_DIR, IndexBuildConfig
from rag_assistant.embeddings import load_embedder, embed_query
from rag_assistant.index_store import (
    load_faiss,
    load_meta_jsonl,
    load_config,
    validate_config,
)
from rag_assistant.retrieval import search


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate retrieval quality (recall@k, MRR)."
    )
    p.add_argument("--eval-file", type=str, default="data/eval/qa.jsonl")
    p.add_argument("--index-dir", type=str, default=str(INDEX_DIR))
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--threshold", type=float, default=0.25)
    p.add_argument("--out", type=str, default="reports/retrieval_eval.csv")
    return p.parse_args()


def load_eval_items(path: Path) -> list[dict]:
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def filename_from_chunk_id(chunk_id: str) -> str:
    left = chunk_id.split("::chunk_")[0]
    return Path(left).name


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    return 1.0 if any(src in retrieved_sources for src in expected_sources) else 0.0


def mrr(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    if not expected_sources:
        return 1.0
    for i, src in enumerate(retrieved_sources, start=1):
        if src in expected_sources:
            return 1.0 / i
    return 0.0


def main():
    args = parse_args()
    eval_path = Path(args.eval_file)
    out_path = Path(args.out)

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

    items = load_eval_items(eval_path)
    rows = []

    for item in items:
        qid = item.get("id", "")
        question = item["question"]
        expected = item.get("expected_sources", [])

        q_vec = embed_query(
            embedder, question, normalize=current_cfg["normalized_embeddings"]
        )
        results = search(index, meta, q_vec, k=args.k)

        top_score = results[0][0] if results else None
        retrieved_sources = [filename_from_chunk_id(r[1]["chunk_id"]) for r in results]

        predicted_unknown = (not results) or (
            top_score is not None and top_score < args.threshold
        )
        should_be_unknown = len(expected) == 0

        rows.append(
            {
                "id": qid,
                "question": question,
                "k": args.k,
                "top_score": top_score,
                "expected_sources": ",".join(expected),
                "retrieved_sources": ",".join(retrieved_sources),
                "recall@k": recall_at_k(retrieved_sources, expected),
                "mrr": mrr(retrieved_sources, expected),
                "predicted_unknown": predicted_unknown,
                "should_be_unknown": should_be_unknown,
                "unknown_correct": (predicted_unknown == should_be_unknown),
            }
        )

    df = pd.DataFrame(rows)

    mean_recall = df["recall@k"].mean()
    mean_mrr = df["mrr"].mean()
    unknown_acc = df["unknown_correct"].mean()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print("=== Retrieval evaluation ===")
    print(f"items: {len(df)}")
    print(f"recall@{args.k}: {mean_recall:.3f}")
    print(f"MRR: {mean_mrr:.3f}")
    print(f"unknown gate accuracy (threshold={args.threshold}): {unknown_acc:.3f}")
    print(f"saved per-question results -> {out_path}")

    print("\n--- Worst 5 by MRR ---")
    worst = df.sort_values("mrr").head(5)[
        ["id", "top_score", "mrr", "expected_sources", "retrieved_sources", "question"]
    ]
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()
