#!/usr/bin/env python3
"""CLI tool for managing RAG documents."""

import argparse
import asyncio
import os
import sys
from pathlib import Path
from typing import Optional

import httpx
from dotenv import load_dotenv

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from memory_hole.database.connection import Database
from memory_hole.embedder.ollama import OllamaEmbedder
from memory_hole.rag.conversion import get_converter, list_supported_extensions
from memory_hole.rag.ingestion import MarkdownIngestion


def load_environment() -> dict:
    """
    Load configuration from environment.

    Returns:
        Dict with configuration values
    """
    load_dotenv()

    config = {
        "database_url": os.getenv("DATABASE_URL"),
        "ollama_host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        "embedding_model": os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest"),
        "block_size": int(os.getenv("BLOCK_SIZE", "1000")),
        "chunk_size": int(os.getenv("CHUNK_SIZE", "512")),
        "chunk_overlap": int(os.getenv("CHUNK_OVERLAP", "64")),
    }

    if not config["database_url"]:
        print("Error: DATABASE_URL not set in environment", file=sys.stderr)
        sys.exit(1)

    return config


async def fetch_url_content(url: str) -> tuple[str, Optional[str]]:
    """
    Fetch content from URL.

    Args:
        url: URL to fetch

    Returns:
        Tuple of (content, content_type)
    """
    async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
        response = await client.get(url)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "").split(";")[0].strip()
        return response.text, content_type


async def add_file(args: argparse.Namespace, config: dict) -> None:
    """
    Add a file to the RAG system.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    file_path = Path(args.path)

    if not file_path.exists():
        print(f"Error: File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    if not file_path.is_file():
        print(f"Error: Not a file: {file_path}", file=sys.stderr)
        sys.exit(1)

    # Get absolute path for consistent storage
    abs_path = str(file_path.resolve())

    # Read file content
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError:
        print(f"Error: Unable to read file as UTF-8: {file_path}", file=sys.stderr)
        sys.exit(1)

    # Find appropriate converter
    converter = get_converter(abs_path)
    if not converter:
        print(f"Error: Unsupported file type: {file_path.suffix}", file=sys.stderr)
        print(f"Supported extensions: {', '.join(list_supported_extensions())}")
        sys.exit(1)

    # Convert to Markdown
    print(f"Converting {file_path.name}...")
    conversion = await converter.convert(content, abs_path)

    # Initialize database and embedder
    db = Database(config["database_url"])
    await db.connect()

    try:
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        # Ingest document
        ingestion = MarkdownIngestion(
            db=db,
            embedder=embedder,
            block_size=config["block_size"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )

        print(f"Ingesting {file_path.name}...")
        chunk_count = await ingestion.ingest_markdown(
            source_type="file",
            source_path=abs_path,
            markdown_content=conversion.markdown,
            original_content=content,
            metadata=conversion.metadata,
        )

        print(f"✓ Added {file_path.name} ({chunk_count} chunks)")

    finally:
        # await db.close()
        pass


async def add_url(args: argparse.Namespace, config: dict) -> None:
    """
    Add a URL to the RAG system.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    url = args.url

    # Fetch URL content
    print(f"Fetching {url}...")
    try:
        content, content_type = await fetch_url_content(url)
    except httpx.HTTPError as e:
        print(f"Error fetching URL: {e}", file=sys.stderr)
        sys.exit(1)

    # Try to find converter based on content type or URL
    converter = get_converter(url, content_type)

    if not converter:
        print(f"Error: Unsupported content type: {content_type}", file=sys.stderr)
        sys.exit(1)

    # Convert to Markdown
    print("Converting to Markdown...")
    conversion = await converter.convert(content, url)

    # Initialize database and embedder
    db = Database(config["database_url"])
    await db.connect()

    try:
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        # Ingest document
        ingestion = MarkdownIngestion(
            db=db,
            embedder=embedder,
            block_size=config["block_size"],
            chunk_size=config["chunk_size"],
            chunk_overlap=config["chunk_overlap"],
        )

        print("Ingesting content...")
        chunk_count = await ingestion.ingest_markdown(
            source_type="url",
            source_path=url,
            markdown_content=conversion.markdown,
            original_content=content,
            metadata=conversion.metadata,
        )

        print(f"✓ Added {url} ({chunk_count} chunks)")

    finally:
        await db.close()


async def list_documents(args: argparse.Namespace, config: dict) -> None:
    """
    List all documents in the RAG system.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        from memory_hole.database.queries import DatabaseQueries

        queries = DatabaseQueries(db.get_pool())
        sources = await queries.list_all_sources()

        if not sources:
            print("No documents found.")
            return

        print(f"\n{len(sources)} document(s) in RAG system:\n")

        for source in sources:
            source_type = source["source_type"]
            source_path = source["source_path"]
            chunk_count = source["chunk_count"]
            updated_at = source["updated_at"]

            # Format path for display
            if source_type == "file":
                display_path = Path(source_path).name
            else:
                display_path = source_path

            print(f"  [{source_type}] {display_path}")
            print(f"    Chunks: {chunk_count}")
            print(f"    Updated: {updated_at}")
            print()

    finally:
        await db.close()


async def reindex_all(args: argparse.Namespace, config: dict) -> None:
    """
    Reindex all documents in the RAG system.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        ingestion = MarkdownIngestion(
            db=db,
            embedder=embedder,
            block_size=config["block_size"],
            chunk_overlap=config["chunk_overlap"],
        )

        print("Reindexing all documents...")
        results = await ingestion.reindex_all()

        if not results:
            print("No documents to reindex.")
            return

        print(f"\nReindexed {len(results)} document(s):\n")

        for source_path, chunk_count in results.items():
            if isinstance(chunk_count, str):
                # Error message
                print(f"  ✗ {source_path}: {chunk_count}")
            else:
                print(f"  ✓ {source_path}: {chunk_count} chunks")

    finally:
        await db.close()


def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Manage RAG documents for Memory Hole",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s add-file document.pdf
  %(prog)s add-file source_code.py
  %(prog)s add-url https://example.com/article
  %(prog)s list
  %(prog)s reindex
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to execute")

    # add-file command
    add_file_parser = subparsers.add_parser(
        "add-file", help="Add a file to the RAG system"
    )
    add_file_parser.add_argument("path", help="Path to file")

    # add-url command
    add_url_parser = subparsers.add_parser("add-url", help="Add a URL to the RAG system")
    add_url_parser.add_argument("url", help="URL to fetch and add")

    # list command
    subparsers.add_parser("list", help="List all documents in RAG system")

    # reindex command
    subparsers.add_parser("reindex", help="Reindex all documents with new embeddings")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Load configuration
    config = load_environment()

    # Execute command
    if args.command == "add-file":
        asyncio.run(add_file(args, config))
    elif args.command == "add-url":
        asyncio.run(add_url(args, config))
    elif args.command == "list":
        asyncio.run(list_documents(args, config))
    elif args.command == "reindex":
        asyncio.run(reindex_all(args, config))


if __name__ == "__main__":
    main()
