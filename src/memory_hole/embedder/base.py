"""Abstract base class for embedder interfaces."""

from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class EmbeddingResult:
    """Result from an embedding generation."""

    embedding: list[float]
    model: str
    dimensions: int


class BaseEmbedder(ABC):
    """Abstract base class for embedder implementations."""

    @abstractmethod
    async def embed_text(self, text: str) -> EmbeddingResult:
        """
        Generate an embedding for the given text.

        Args:
            text: Text to embed

        Returns:
            EmbeddingResult containing the vector and metadata
        """
        pass

    @abstractmethod
    async def embed_batch(self, texts: list[str]) -> list[EmbeddingResult]:
        """
        Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed

        Returns:
            List of EmbeddingResult objects
        """
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """
        Check if the embedder service is available.

        Returns:
            True if service is healthy, False otherwise
        """
        pass

    @abstractmethod
    def get_dimensions(self) -> int:
        """
        Get the dimensionality of the embeddings produced.

        Returns:
            Number of dimensions in the embedding vector
        """
        pass
