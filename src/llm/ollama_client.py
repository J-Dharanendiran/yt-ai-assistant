"""Small wrapper around the official Ollama Python client."""

from __future__ import annotations


class OllamaServiceError(RuntimeError):
    """Raised when Ollama is unavailable or a model request fails."""


class OllamaClient:
    def __init__(
        self,
        host: str = "http://localhost:11434",
        chat_model: str = "gemma4:e4b",
        embedding_model: str = "nomic-embed-text:latest",
    ) -> None:
        try:
            import ollama
        except ImportError as exc:
            raise OllamaServiceError("The Ollama Python package is missing. Run: pip install ollama") from exc

        self.host = host
        self.chat_model = chat_model
        self.embedding_model = embedding_model
        self._client = ollama.Client(host=host)

    @staticmethod
    def _field(value, name: str, default=None):
        if isinstance(value, dict):
            return value.get(name, default)
        return getattr(value, name, default)

    def list_models(self) -> list[str]:
        """Return installed Ollama model names."""
        try:
            response = self._client.list()
            model_items = self._field(response, "models", []) or []
            names: list[str] = []
            for item in model_items:
                name = self._field(item, "model") or self._field(item, "name")
                if name:
                    names.append(str(name))
            return names
        except Exception as exc:
            raise OllamaServiceError(
                f"Cannot connect to Ollama at {self.host}. Start the Ollama application and try again."
            ) from exc

    def validate_models(self) -> None:
        """Raise a helpful error when either configured model is not installed."""
        installed = self.list_models()
        missing = [
            model
            for model in (self.chat_model, self.embedding_model)
            if model not in installed
        ]
        if missing:
            raise OllamaServiceError(
                "These configured Ollama models are not installed: "
                + ", ".join(missing)
                + ". Check `ollama list` or update the model names in the app sidebar."
            )

    def generate(self, prompt: str, *, json_mode: bool = False, temperature: float = 0.2) -> str:
        """Generate text using the configured chat model."""
        try:
            kwargs = {
                "model": self.chat_model,
                "prompt": prompt,
                "options": {"temperature": temperature},
            }
            if json_mode:
                kwargs["format"] = "json"
            response = self._client.generate(**kwargs)
            content = self._field(response, "response", "")
            if not str(content).strip():
                raise OllamaServiceError("Ollama returned an empty response.")
            return str(content).strip()
        except OllamaServiceError:
            raise
        except Exception as exc:
            raise OllamaServiceError(
                f"Gemma could not generate a response. Check that Ollama is running and "
                f"`{self.chat_model}` is available. Details: {exc}"
            ) from exc

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of already-prefixed texts."""
        if not texts:
            return []
        try:
            response = self._client.embed(model=self.embedding_model, input=texts, truncate=True)
            embeddings = self._field(response, "embeddings", []) or []
            if len(embeddings) != len(texts):
                raise OllamaServiceError(
                    f"Ollama returned {len(embeddings)} embeddings for {len(texts)} input texts."
                )
            return embeddings
        except OllamaServiceError:
            raise
        except Exception as exc:
            raise OllamaServiceError(
                f"Nomic could not generate embeddings. Check that Ollama is running and "
                f"`{self.embedding_model}` is available. Details: {exc}"
            ) from exc
