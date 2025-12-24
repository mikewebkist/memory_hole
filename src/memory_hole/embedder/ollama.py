"""Ollama embedder implementation."""

from typing import Optional

from ollama import AsyncClient

from .base import BaseEmbedder, EmbeddingResult


class OllamaEmbedder(BaseEmbedder):
    """Embedder implementation using Ollama Python library."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text:latest",
        timeout: float = 60.0,
    ) -> None:
        """
        Initialize Ollama embedder client.

        Args:
            base_url: Ollama API base URL
            model: Embedding model name to use
            timeout: Request timeout in seconds
        """
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._client = AsyncClient(host=base_url, timeout=timeout)
        self._dimensions: Optional[int] = None

    async def close(self) -> None:
        """Close the client (no-op for ollama client)."""
        pass

    async def __aenter__(self) -> "OllamaEmbedder":
        """Async context manager entry."""
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.close()

    async def embed_text(self, text: str) -> EmbeddingResult:
        """
        Generate an embedding for the given text.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult containing the vector and metadata
        """
        response = await self._client.embeddings(model=self.model, prompt=text)
        embedding = response["embedding"]

        # Cache dimensions on first call
        if self._dimensions is None:
            self._dimensions = len(embedding)

        return EmbeddingResult(
            embedding=embedding,
            model=self.model,
            dimensions=len(embedding),
        )

    async def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of EmbeddingResult objects
        """
        # Ollama doesn't have a native batch endpoint, so we'll process sequentially
        # with some concurrency control to avoid overwhelming the service
        results = []
        for text in texts:
            result = await self.embed_text(text)
            results.append(result)
        return results

    async def health_check(self) -> bool:
        """
        Check if the Ollama service is available.

        Returns:
            True if service is healthy, False otherwise
        """
        try:
            await self._client.list()
            return True
        except Exception:
            return False

    def get_dimensions(self) -> int:
        """
        Get the dimensionality of the embeddings produced.

        Returns:
            Number of dimensions in the embedding vector
        """
        # For nomic-embed-text, dimensions are 768
        # This should be determined dynamically on first embedding call
        if self._dimensions is not None:
            return self._dimensions

        # Default dimensions for nomic-embed-text
        return 768
