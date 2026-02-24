from __future__ import annotations
import numpy as np


def search(
    index, meta: list[dict], q_vec: np.ndarray, k: int = 5
) -> list[tuple[float, dict]]:
    scores, idxs = index.search(q_vec, k)
    results: list[tuple[float, dict]] = []
    for score, idx in zip(scores[0], idxs[0]):
        rec = meta[int(idx)]
        results.append((float(score), rec))
    return results


def build_context(results: list[tuple[float, dict]], max_chars: int = 8000) -> str:
    parts = []
    total = 0
    for _, rec in results:
        cid = rec["chunk_id"]
        txt = rec["text"].strip()
        block = f"[{cid}]\n{txt}\n"
        if total + len(block) > max_chars:
            break
        parts.append(block)
        total += len(block)
    return "\n".join(parts)
