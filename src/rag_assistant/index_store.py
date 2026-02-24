from __future__ import annotations
from pathlib import Path
import json
import faiss


class IndexConfigError(RuntimeError):
    pass


def save_faiss(index, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(outpath))


def load_faiss(path: Path):
    return faiss.read_index(str(path))


def save_meta_jsonl(meta: list[dict], outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with outpath.open("w", encoding="utf-8") as f:
        for rec in meta:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_meta_jsonl(path: Path) -> list[dict]:
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def save_config(cfg: dict, outpath: Path) -> None:
    outpath.parent.mkdir(parents=True, exist_ok=True)
    outpath.write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_config(saved: dict, current: dict) -> None:
    def fail(msg: str):
        raise IndexConfigError(msg)

    if saved["embed_model"] != current["embed_model"]:
        fail(
            f"Embedding model mismatch: {saved['embed_model']} vs {current['embed_model']}"
        )
    if saved["normalized_embeddings"] != current["normalized_embeddings"]:
        fail("Embedding normalization mismatch")
    if saved["faiss_index"] != current["faiss_index"]:
        fail("FAISS index type mismatch")

    if saved["chunk_size"] != current["chunk_size"]:
        print("Warning: chunk_size differs from index build")
    if saved["chunk_overlap"] != current["chunk_overlap"]:
        print("Warning: chunk_overlap differs from index build")
