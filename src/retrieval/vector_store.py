"""In-memory FAISS index for transcript chunk retrieval."""

from __future__ import annotations

import numpy as np


class VectorStoreError(RuntimeError):
    """Raised when the FAISS index cannot be built or searched."""


class VectorStore:
    def __init__(self) -> None:
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError("FAISS is not installed. Run: pip install faiss-cpu") from exc

        self._faiss = faiss
        self._index = None
        self._chunks: list[dict] = []
        self._dimension: int | None = None

    def build(self, chunks: list[dict], embeddings: np.ndarray) -> None:
        """Build a cosine-similarity index from chunk embeddings."""
        if not chunks:
            raise VectorStoreError("Cannot build a vector index without transcript chunks.")

        vectors = np.asarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
            raise VectorStoreError("The number of embeddings must match the number of transcript chunks.")
        if vectors.shape[1] == 0:
            raise VectorStoreError("Embedding vectors have zero dimensions.")
        if not np.isfinite(vectors).all():
            raise VectorStoreError("Embedding vectors contain invalid numeric values.")

        normalized = vectors.copy()
        self._faiss.normalize_L2(normalized)
        self._dimension = int(normalized.shape[1])
        self._index = self._faiss.IndexFlatIP(self._dimension)
        self._index.add(normalized)
        self._chunks = list(chunks)

    def search(self, query_embedding: np.ndarray, top_k: int = 4) -> list[dict]:
        """Return the most relevant chunks, ordered by cosine similarity."""
        if self._index is None or self._dimension is None:
            raise VectorStoreError("The video has not been indexed yet.")
        if top_k < 1:
            raise ValueError("top_k must be at least one.")

        query = np.asarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Query embedding dimension {query.shape[1]} does not match index dimension {self._dimension}."
            )
        if not np.isfinite(query).all():
            raise VectorStoreError("Query embedding contains invalid numeric values.")

        self._faiss.normalize_L2(query)
        scores, indices = self._index.search(query, min(top_k, len(self._chunks)))

        results: list[dict] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            result = dict(self._chunks[int(index)])
            result["score"] = float(score)
            results.append(result)
        return results

    @property
    def size(self) -> int:
        return len(self._chunks)
