"""Converter registry for document type routing."""

from typing import Optional

from .base import DocumentConverter

# Global registry of converters
_CONVERTERS: list[DocumentConverter] = []


def register_converter(converter: DocumentConverter) -> None:
    """
    Register a document converter.

    Args:
        converter: Converter instance to register
    """
    _CONVERTERS.append(converter)


def get_converter(
    file_path: str, content_type: Optional[str] = None
) -> Optional[DocumentConverter]:
    """
    Get appropriate converter for a file.

    Args:
        file_path: Path to the file
        content_type: Optional MIME type

    Returns:
        Converter instance if found, None otherwise
    """
    for converter in _CONVERTERS:
        if converter.supports(file_path, content_type):
            return converter
    return None


def list_supported_extensions() -> list[str]:
    """
    List all supported file extensions.

    Returns:
        List of file extensions (with dots)
    """
    extensions = set()
    for converter in _CONVERTERS:
        if hasattr(converter, "extensions"):
            extensions.update(converter.extensions)
    return sorted(extensions)
