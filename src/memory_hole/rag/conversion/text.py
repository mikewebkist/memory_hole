"""Markdown and plain text converters."""

from pathlib import Path
from typing import Optional

from .base import ConversionResult, DocumentConverter


class MarkdownConverter(DocumentConverter):
    """Converter for Markdown files (pass-through)."""

    extensions = {".md", ".markdown", ".mdown", ".mkd"}

    def supports(self, file_path: str, content_type: Optional[str] = None) -> bool:
        """Check if file is Markdown."""
        suffix = Path(file_path).suffix.lower()
        return suffix in self.extensions

    async def convert(self, content: str, file_path: str) -> ConversionResult:
        """Pass through Markdown content unchanged."""
        return ConversionResult(
            markdown=content,
            metadata={"converter": "markdown", "original_format": "markdown"},
        )


class PlainTextConverter(DocumentConverter):
    """Converter for plain text files."""

    extensions = {".txt", ".text", ".log"}

    def supports(self, file_path: str, content_type: Optional[str] = None) -> bool:
        """Check if file is plain text."""
        suffix = Path(file_path).suffix.lower()
        return suffix in self.extensions

    async def convert(self, content: str, file_path: str) -> ConversionResult:
        """Strip leading and ending whitespace from each line."""
        stripped_lines = [line.strip() for line in content.splitlines()]
        stripped_content = "\n".join(stripped_lines)
        return ConversionResult(
            markdown=stripped_content,
            metadata={"converter": "plaintext", "original_format": "text"},
        )
