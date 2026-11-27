import sys
import types

from src.llm.ollama_client import OllamaClient


class FakeOllamaResponse:
    def __init__(self, **values):
        self.__dict__.update(values)


class FakeOllamaAPI:
    def __init__(self, host):
        self.host = host
        self.generated_kwargs = None
        self.embedded_kwargs = None

    def list(self):
        return FakeOllamaResponse(
            models=[
                FakeOllamaResponse(model="gemma4:e4b"),
                FakeOllamaResponse(model="nomic-embed-text:latest"),
            ]
        )

    def generate(self, **kwargs):
        self.generated_kwargs = kwargs
        return FakeOllamaResponse(response='{"answer": "ok"}')

    def embed(self, **kwargs):
        self.embedded_kwargs = kwargs
        return FakeOllamaResponse(embeddings=[[0.1, 0.2]])


def test_ollama_client_lists_models_and_generates_json(monkeypatch):
    api_instance = None

    def client_factory(host):
        nonlocal api_instance
        api_instance = FakeOllamaAPI(host)
        return api_instance

    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(Client=client_factory))
    client = OllamaClient(chat_model="gemma4:e4b", embedding_model="nomic-embed-text:latest")

    client.validate_models()
    result = client.generate("Return JSON", json_mode=True)

    assert result == '{"answer": "ok"}'
    assert api_instance.generated_kwargs["format"] == "json"
    assert api_instance.host == "http://localhost:11434"


def test_ollama_client_embeds_batch(monkeypatch):
    api_instance = FakeOllamaAPI("http://localhost:11434")
    monkeypatch.setitem(
        sys.modules,
        "ollama",
        types.SimpleNamespace(Client=lambda host: api_instance),
    )
    client = OllamaClient()

    vectors = client.embed_texts(["search_document: hello"])

    assert vectors == [[0.1, 0.2]]
    assert api_instance.embedded_kwargs["input"] == ["search_document: hello"]
