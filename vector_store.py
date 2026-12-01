"""
Lightweight JSON-backed vector store + Google Gemini embedding client.
Designed for fast cold starts and small bundle size on serverless platforms
(e.g. Vercel) without requiring PyTorch, sentence-transformers, or ChromaDB.
"""
from __future__ import annotations

import json
import math
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

VECTOR_STORE_PATH = BASE_DIR / "data" / "vector_store.json"
CORPUS_PATH = BASE_DIR / "data" / "corpus.json"
TMP_VECTOR_STORE_PATH = Path("/tmp/telecom_vector_store.json")
EMBED_MODEL = "models/gemini-embedding-001"
EMBED_DIM = 768
_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "for",
    "from", "how", "i", "if", "in", "is", "it", "my", "of", "on", "or",
    "should", "so", "that", "the", "this", "to", "what", "when", "why",
    "with", "you", "your",
}


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in _STOPWORDS and len(t) > 1]


def lexical_score(query: str, text: str) -> float:
    """Fallback keyword overlap score when embedding API is unavailable."""
    q_tokens = _tokenize(query)
    if not q_tokens:
        return 0.0
    t_tokens = set(_tokenize(text))
    matches = sum(1 for tok in q_tokens if tok in t_tokens)
    return matches / math.sqrt(len(q_tokens) * (len(t_tokens) + 1))


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length float vectors."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def embed_query(text: str, timeout: float = 12.0) -> list[float] | None:
    """Embed a single query using Gemini Embedding API. Returns None on failure."""
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        return None
    url = f"{_GEMINI_BASE_URL}/{EMBED_MODEL}:embedContent"
    payload = {
        "model": EMBED_MODEL,
        "content": {"parts": [{"text": text}]},
        "taskType": "RETRIEVAL_QUERY",
        "outputDimensionality": EMBED_DIM,
    }
    try:
        resp = httpx.post(url, params={"key": api_key}, json=payload, timeout=timeout)
        resp.raise_for_status()
        values = resp.json().get("embedding", {}).get("values")
        return values if isinstance(values, list) and values else None
    except Exception:
        return None


def embed_documents(
    texts: list[str],
    batch_size: int = 50,
    timeout: float = 30.0,
) -> list[list[float]]:
    """Embed multiple documents in batches using Gemini batchEmbedContents."""
    api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is required to embed documents.")

    url = f"{_GEMINI_BASE_URL}/{EMBED_MODEL}:batchEmbedContents"
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        requests_body = [
            {
                "model": EMBED_MODEL,
                "content": {"parts": [{"text": text}]},
                "taskType": "RETRIEVAL_DOCUMENT",
                "outputDimensionality": EMBED_DIM,
            }
            for text in batch
        ]
        resp = httpx.post(
            url,
            params={"key": api_key},
            json={"requests": requests_body},
            timeout=timeout,
        )
        resp.raise_for_status()
        embeddings = resp.json().get("embeddings", [])
        if len(embeddings) != len(batch):
            raise RuntimeError(
                f"Expected {len(batch)} embeddings, received {len(embeddings)}"
            )
        all_embeddings.extend(item["values"] for item in embeddings)

    return all_embeddings


def _empty_store() -> dict[str, list[dict[str, Any]]]:
    return {"faq": [], "tickets": [], "guides": []}


def _hydrate_from_corpus(
    corpus_path: Path = CORPUS_PATH,
    cache_path: Path = TMP_VECTOR_STORE_PATH,
) -> dict[str, list[dict[str, Any]]]:
    """Build vector store from data/corpus.json when precomputed vectors are absent."""
    if not corpus_path.exists():
        return _empty_store()

    with corpus_path.open("r", encoding="utf-8") as fh:
        corpus = json.load(fh)

    store = _empty_store()
    for collection in ("faq", "tickets", "guides"):
        items = corpus.get(collection, [])
        if not items:
            continue
        texts = [item["content"] for item in items]
        try:
            vectors = embed_documents(texts)
        except Exception:
            vectors = [[] for _ in texts]
        store[collection] = [
            {
                "content": item["content"],
                "metadata": item.get("metadata", {}),
                "embedding": [round(float(v), 6) for v in vec] if vec else [],
            }
            for item, vec in zip(items, vectors)
        ]

    try:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", encoding="utf-8") as fh:
            json.dump(store, fh, ensure_ascii=False, separators=(",", ":"))
    except Exception:
        pass

    return store


def load_store(store_path: Path = VECTOR_STORE_PATH) -> dict[str, list[dict[str, Any]]]:
    """Load the persisted vector store JSON, hydrating from corpus if needed."""
    for candidate in (store_path, TMP_VECTOR_STORE_PATH):
        if candidate.exists():
            with candidate.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            return {
                "faq": data.get("faq", []),
                "tickets": data.get("tickets", []),
                "guides": data.get("guides", []),
            }
    return _hydrate_from_corpus()


@lru_cache(maxsize=1)
def get_cached_store() -> dict[str, list[dict[str, Any]]]:
    """Load and cache the vector store in memory for fast serverless queries."""
    return load_store()


def _write_corpus_snapshot(
    store: dict[str, list[dict[str, Any]]],
    corpus_path: Path = CORPUS_PATH,
) -> None:
    """Save compact text+metadata corpus without embeddings for lightweight deploys."""
    compact = {
        collection: [
            {"content": rec["content"], "metadata": rec.get("metadata", {})}
            for rec in records
        ]
        for collection, records in store.items()
    }
    corpus_path.parent.mkdir(parents=True, exist_ok=True)
    with corpus_path.open("w", encoding="utf-8") as fh:
        json.dump(compact, fh, ensure_ascii=False, separators=(",", ":"))


def save_collection(
    collection: str,
    records: list[dict[str, Any]],
    store_path: Path = VECTOR_STORE_PATH,
) -> int:
    """Replace a collection's records in data/vector_store.json and clear cache."""
    if store_path.exists():
        with store_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
        store = {
            "faq": raw.get("faq", []),
            "tickets": raw.get("tickets", []),
            "guides": raw.get("guides", []),
        }
    else:
        store = _empty_store()
    store[collection] = records
    store_path.parent.mkdir(parents=True, exist_ok=True)
    with store_path.open("w", encoding="utf-8") as fh:
        json.dump(store, fh, ensure_ascii=False, separators=(",", ":"))
    _write_corpus_snapshot(store)
    get_cached_store.cache_clear()
    return len(records)


def upsert_documents(
    collection: str,
    docs: list[tuple[str, dict[str, Any]]],
    store_path: Path = VECTOR_STORE_PATH,
) -> int:
    """Embed (page_content, metadata) pairs and save them into a collection."""
    texts = [content for content, _ in docs]
    vectors = embed_documents(texts)
    records = [
        {
            "content": content,
            "metadata": metadata,
            "embedding": [round(float(v), 6) for v in vector],
        }
        for (content, metadata), vector in zip(docs, vectors)
    ]
    return save_collection(collection, records, store_path=store_path)


def search_collection(
    collection: str,
    query: str,
    query_embedding: list[float] | None,
    k: int = 3,
    store: dict[str, list[dict[str, Any]]] | None = None,
) -> list[tuple[dict[str, Any], float]]:
    """Return top-k (record, score) results from one collection."""
    data = store if store is not None else get_cached_store()
    records = data.get(collection, [])
    if not records or k <= 0:
        return []

    scored: list[tuple[dict[str, Any], float]] = []
    for rec in records:
        if query_embedding is not None and rec.get("embedding"):
            sem = cosine_similarity(query_embedding, rec["embedding"])
            lex = lexical_score(query, rec["content"])
            score = sem + 0.08 * lex
        else:
            score = lexical_score(query, rec["content"])
        scored.append((rec, score))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored[:k]
