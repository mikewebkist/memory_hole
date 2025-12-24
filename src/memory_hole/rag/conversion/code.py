"""Source code converters."""

from pathlib import Path
from typing import Optional

from .base import ConversionResult, DocumentConverter

# Mapping of file extensions to language identifiers for code blocks
LANGUAGE_MAP = {
    # Python
    ".py": "python",
    ".pyw": "python",
    ".pyi": "python",
    # JavaScript/TypeScript
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    # Web
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "scss",
    ".sass": "sass",
    ".less": "less",
    # Java/JVM
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".scala": "scala",
    ".groovy": "groovy",
    # C/C++
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    # C#
    ".cs": "csharp",
    # Go
    ".go": "go",
    # Rust
    ".rs": "rust",
    # Ruby
    ".rb": "ruby",
    # PHP
    ".php": "php",
    # Swift
    ".swift": "swift",
    # Shell
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "zsh",
    ".fish": "fish",
    # Config/Data
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".ini": "ini",
    ".cfg": "ini",
    ".conf": "conf",
    # SQL
    ".sql": "sql",
    # R
    ".r": "r",
    ".R": "r",
    # Lua
    ".lua": "lua",
    # Perl
    ".pl": "perl",
    ".pm": "perl",
}


class SourceCodeConverter(DocumentConverter):
    """Converter for source code files."""

    extensions = set(LANGUAGE_MAP.keys())

    def supports(self, file_path: str, content_type: Optional[str] = None) -> bool:
        """Check if file is a supported source code type."""
        suffix = Path(file_path).suffix.lower()
        return suffix in self.extensions

    async def convert(self, content: str, file_path: str) -> ConversionResult:
        """Convert source code to Markdown code block."""
        suffix = Path(file_path).suffix.lower()
        language = LANGUAGE_MAP.get(suffix, "")

        # Add filename as heading for context
        filename = Path(file_path).name
        markdown = f"# {filename}\n\n```{language}\n{content}\n```"

        return ConversionResult(
            markdown=markdown,
            metadata={
                "converter": "source_code",
                "original_format": "code",
                "language": language,
            },
        )
