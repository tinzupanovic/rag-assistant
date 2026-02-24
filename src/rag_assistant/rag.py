from __future__ import annotations
import ollama

from .prompts import SYSTEM_PROMPT
from .config import FALLBACK


def clean_answer(text: str) -> str:
    t = text.strip()
    if FALLBACK.lower() in t.lower():
        return FALLBACK
    t = "\n".join([line.rstrip() for line in t.splitlines()]).strip()
    return t


def generate_answer(question: str, context: str, model: str, temperature: float) -> str:
    user_msg = f"""Question: {question}

Context:
{context}
"""
    resp = ollama.chat(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        options={"temperature": temperature},
    )
    return resp["message"]["content"]
