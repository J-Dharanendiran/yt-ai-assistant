import sys
import types

import numpy as np
import pytest


class FakeIndexFlatIP:
    def __init__(self, dimension):
        self.dimension = dimension
        self.vectors = np.empty((0, dimension), dtype=np.float32)

    def add(self, vectors):
        self.vectors = np.vstack([self.vectors, vectors])

    def search(self, query, count):
        scores = query @ self.vectors.T
        indices = np.argsort(-scores, axis=1)[:, :count]
        sorted_scores = np.take_along_axis(scores, indices, axis=1)
        return sorted_scores.astype(np.float32), indices.astype(np.int64)


class FakeFaiss(types.SimpleNamespace):
    IndexFlatIP = FakeIndexFlatIP

    @staticmethod
    def normalize_L2(vectors):
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1
        vectors /= norms


def test_vector_store_build_and_search(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", FakeFaiss())
    from src.retrieval.vector_store import VectorStore

    chunks = [
        {"chunk_id": 0, "text": "first source", "start": 0.0, "end": 2.0},
        {"chunk_id": 1, "text": "second source", "start": 3.0, "end": 5.0},
    ]
    embeddings = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    store = VectorStore()
    store.build(chunks, embeddings)
    results = store.search(np.asarray([0.9, 0.1], dtype=np.float32), top_k=1)

    assert store.size == 2
    assert len(results) == 1
    assert results[0]["chunk_id"] == 0
    assert results[0]["score"] > 0.9


def test_vector_store_rejects_embedding_count_mismatch(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", FakeFaiss())
    from src.retrieval.vector_store import VectorStore, VectorStoreError

    store = VectorStore()
    with pytest.raises(VectorStoreError):
        store.build([{"text": "one"}, {"text": "two"}], np.asarray([[1.0, 0.0]], dtype=np.float32))
