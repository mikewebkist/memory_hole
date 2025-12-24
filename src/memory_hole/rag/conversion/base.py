"""Base document converter interface."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass
class ConversionResult:
    """Result of document conversion."""

    markdown: str
    metadata: Optional[dict] = None


class DocumentConverter(ABC):
    """Abstract base class for document converters."""

    @abstractmethod
    def supports(self, file_path: str, content_type: Optional[str] = None) -> bool:
        """
        Check if this converter supports the given file.

        Args:
            file_path: Path to the file
            content_type: Optional MIME type

        Returns:
            True if this converter can handle the file
        """
        pass

    @abstractmethod
    async def convert(self, content: str, file_path: str) -> ConversionResult:
        """
        Convert content to Markdown.

        Args:
            content: Original file content
            file_path: Path to the file (for metadata)

        Returns:
            ConversionResult with markdown and optional metadata
        """
        pass
