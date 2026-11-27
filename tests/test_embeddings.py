import numpy as np

from src.embeddings.embedder import Embedder


class FakeOllamaClient:
    def __init__(self):
        self.calls = []

    def embed_texts(self, texts):
        self.calls.append(texts)
        return [[1.0, 0.0, 0.5] for _ in texts]


def test_embed_chunks_uses_document_prefix_and_batches():
    client = FakeOllamaClient()
    embedder = Embedder(client, batch_size=2)
    chunks = [{"text": f"chunk {index}"} for index in range(3)]

    vectors = embedder.embed_chunks(chunks)

    assert vectors.shape == (3, 3)
    assert client.calls[0][0].startswith("search_document: ")
    assert len(client.calls) == 2


def test_embed_query_uses_query_prefix():
    client = FakeOllamaClient()
    embedder = Embedder(client)

    vector = embedder.embed_query("What is RAG?")

    assert isinstance(vector, np.ndarray)
    assert vector.shape == (3,)
    assert client.calls[0] == ["search_query: What is RAG?"]
