from __future__ import annotations
from pathlib import Path
import re


def list_files(folder: Path) -> list[Path]:
    exts = {".md", ".txt"}
    return sorted([p for p in folder.rglob("*") if p.suffix.lower() in exts])


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def normalize_text(text: str) -> str:
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
