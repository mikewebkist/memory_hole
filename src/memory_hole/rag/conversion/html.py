"""HTML converter using html2text for Markdown conversion."""

from pathlib import Path
from typing import Optional

try:
    import html2text
except ImportError:
    html2text = None

from .base import ConversionResult, DocumentConverter


class HTMLConverter(DocumentConverter):
    """Converter for HTML files to Markdown."""

    extensions = {".html", ".htm"}

    def __init__(self) -> None:
        """Initialize HTML converter."""
        if html2text is None:
            raise ImportError(
                "html2text is required for HTML conversion. "
                "Install with: uv pip install html2text"
            )
        self.converter = html2text.HTML2Text()
        self.converter.ignore_links = False
        self.converter.ignore_images = False
        self.converter.body_width = 0  # No line wrapping

    def supports(self, file_path: str, content_type: Optional[str] = None) -> bool:
        """Check if file is HTML."""
        suffix = Path(file_path).suffix.lower()
        is_html_extension = suffix in self.extensions

        # Also check content type if provided
        if content_type:
            is_html_type = content_type.startswith("text/html")
            return is_html_extension or is_html_type

        return is_html_extension

    async def convert(self, content: str, file_path: str) -> ConversionResult:
        """Convert HTML to Markdown."""
        print("Converting HTML to Markdown...")
        markdown = self.converter.handle(content)

        return ConversionResult(
            markdown=markdown,
            metadata={"converter": "html", "original_format": "html"},
        )
