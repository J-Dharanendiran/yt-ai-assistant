import json

from src.services.summarizer import summarize_video


class FakeOllamaClient:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt, *, json_mode=False, temperature=0.2):
        self.calls += 1
        if json_mode:
            return json.dumps(
                {
                    "title": "Intro to RAG",
                    "overview": "RAG retrieves context before generating an answer.",
                    "main_topics": ["Retrieval", "Generation"],
                    "key_takeaways": ["Retrieve relevant context first."],
                    "suggested_questions": ["What is retrieval?"],
                }
            )
        return "This part explains retrieval-augmented generation."


def test_summarize_video_returns_expected_fields():
    client = FakeOllamaClient()
    result = summarize_video([{"text": "RAG retrieves relevant context before generation."}], client)

    assert result["title"] == "Intro to RAG"
    assert "retrieves context" in result["overview"]
    assert result["main_topics"] == ["Retrieval", "Generation"]
    assert result["key_takeaways"]
    assert result["suggested_questions"]
    assert client.calls == 2
