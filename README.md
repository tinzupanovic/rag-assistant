# Local RAG Assistant (FAISS + SentenceTransformers + Ollama)

Local Retrieval-Augmented Generation (RAG) assistant that answers questions over a folder of documents (.md / .txt) using vector search and a locally running LLM.

The system ingests documents, chunks and embeds them, retrieves the most relevant passages using FAISS, and generates grounded answers with citations using Ollama.

Pipeline overview:

```
Documents → Chunks → Embeddings → FAISS → Retrieval → LLM → Answer + citations
```

This repo includes:
- document ingestion + chunking pipeline
- FAISS vector index build and persistence
- similarity-based retrieval with threshold gating
- local LLM answer generation with citations
- retrieval evaluation (Recall@k, MRR, unknown detection)
- CLI interface for indexing and querying

---

## Results (summary)
- Retrieval recall@5: ~1.00 (on small curated eval set)
- Mean Reciprocal Rank (MRR): ~1.00
- Unknown-question gating accuracy: ~1.00 (similarity threshold = 0.25)

Note: results depend on document diversity and evaluation set size.
This project focuses on correctness, grounding, and system design rather than leaderboard-style metrics.

---

## Dataset / Documents

This project operates on local documents provided by the user.
- Supported formats: .md, .txt
- Documents are recursively loaded from:
- data/raw_docs/ (ignored by git)

The system:
- normalizes text
- chunks documents with overlap
- embeds chunks using a SentenceTransformer
- stores embeddings + metadata in a FAISS index

---

## Setup

### Requirements
- Python 3.11+
- Poetry
- Ollama installed locally with a pulled model (e.g. llama3.2)

Install dependencies:

```bash
poetry install
```

Make sure your Ollama model is available:

```bash
ollama pull llama3.2
```

## Running

Run commands from the project root.

### Build FAISS index

Ingest documents and build the vector index:

```bash
PYTHONPATH=src poetry run python scripts/build_index.py
```

Outputs:
- data/index/index.faiss
- data/index/meta.jsonl
- data/index/config.json

### Ask a question (RAG)

Query the indexed documents:

```bash
PYTHONPATH=src poetry run python scripts/ask.py "What is synaptic plasticity?"
```

Example output:
Synaptic plasticity refers to the ability of synapses to change their strength based on experience, which underlies learning and memory. [human_memory.txt::chunk_00001]

If the answer is not supported by documents:
I don't know based on the provided documents.

Optional flags:
- --k top-k retrieved chunks
- --threshold similarity threshold for fallback
- --model Ollama model name
- --show-sources print retrieved chunks and scores

### Retrieval evaluation

Evaluate retrieval quality on a small labeled QA set:

```bash
PYTHONPATH=src poetry run python scripts/eval_retrieval.py
```

Outputs:
- reports/retrieval_eval.csv
- printed metrics:
- recall@k
- MRR
- unknown-question accuracy

---

## Artifacts

Generated artifacts (ignored by git by default):
- data/index/ — FAISS index + metadata
- reports/retrieval_eval.csv — per-question retrieval evaluation

---

## Notes
- All inference is fully local (no external APIs).
- FAISS uses inner product with normalized embeddings (cosine similarity).
- A similarity threshold prevents hallucinated answers.
- Model selection and generation parameters are configurable via CLI.
- Designed for clarity and correctness rather than framework-heavy abstractions.