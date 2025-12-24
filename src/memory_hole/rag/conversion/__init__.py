"""Document conversion utilities for RAG system."""

from .base import DocumentConverter
from .registry import get_converter, list_supported_extensions, register_converter


def _register_default_converters() -> None:
    """Register all default converters."""
    from .code import SourceCodeConverter
    from .text import MarkdownConverter, PlainTextConverter

    # Register converters (order matters - first match wins)
    register_converter(MarkdownConverter())
    register_converter(PlainTextConverter())
    register_converter(SourceCodeConverter())

    # Try to register HTML converter (requires html2text)
    try:
        from .html import HTMLConverter

        register_converter(HTMLConverter())
    except ImportError:
        pass  # HTML conversion not available


# Auto-register converters on import
_register_default_converters()

__all__ = [
    "DocumentConverter",
    "get_converter",
    "register_converter",
    "list_supported_extensions",
]
