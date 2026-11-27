"""Generate Nomic embeddings for transcript chunks and user questions."""

from __future__ import annotations

import numpy as np


class Embedder:
    def __init__(self, ollama_client, batch_size: int = 16) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be greater than zero.")
        self.ollama_client = ollama_client
        self.batch_size = batch_size

    def embed_chunks(self, chunks: list[dict]) -> np.ndarray:
        """Embed transcript chunks using Nomic's document task prefix."""
        if not chunks:
            raise ValueError("There are no transcript chunks to embed.")

        vectors: list[list[float]] = []
        for offset in range(0, len(chunks), self.batch_size):
            batch = chunks[offset : offset + self.batch_size]
            inputs = [f"search_document: {chunk['text']}" for chunk in batch]
            vectors.extend(self.ollama_client.embed_texts(inputs))

        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != len(chunks):
            raise ValueError("The embedding model returned an invalid embedding matrix.")
        if not np.isfinite(matrix).all():
            raise ValueError("The embedding model returned non-finite values.")
        return matrix

    def embed_query(self, question: str) -> np.ndarray:
        """Embed one user question using Nomic's query task prefix."""
        cleaned_question = (question or "").strip()
        if not cleaned_question:
            raise ValueError("Enter a question before searching the video.")

        vectors = self.ollama_client.embed_texts([f"search_query: {cleaned_question}"])
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[0] != 1:
            raise ValueError("The embedding model returned an invalid query embedding.")
        if not np.isfinite(matrix).all():
            raise ValueError("The embedding model returned non-finite values.")
        return matrix[0]
