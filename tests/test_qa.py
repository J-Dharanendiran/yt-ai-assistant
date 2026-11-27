from src.services.qa_service import answer_question


class FakeEmbedder:
    def embed_query(self, question):
        assert question == "What is RAG?"
        return [0.1, 0.2, 0.3]


class FakeVectorStore:
    def search(self, query_embedding, top_k=4):
        assert top_k == 4
        return [
            {
                "chunk_id": 0,
                "text": "RAG retrieves relevant context before generating an answer.",
                "start": 12.0,
                "end": 19.0,
                "score": 0.91,
            }
        ]


class FakeOllamaClient:
    def generate(self, prompt, temperature=0.1):
        assert "What is RAG?" in prompt
        assert "RAG retrieves relevant context" in prompt
        return "RAG retrieves relevant context before generating an answer. [Source 1]"


def test_answer_question_returns_grounded_answer_and_sources():
    result = answer_question("What is RAG?", FakeEmbedder(), FakeVectorStore(), FakeOllamaClient())

    assert "[Source 1]" in result["answer"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["start"] == 12.0
