#!/usr/bin/env python3
"""CLI tool for chat summarization."""

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from memory_hole.database.connection import Database
from memory_hole.database.connection import Database
from memory_hole.database.queries import DatabaseQueries
from memory_hole.embedder.ollama import OllamaEmbedder
from memory_hole.llm.base import BaseLLM
from memory_hole.llm.ollama import OllamaLLM
from memory_hole.llm.openai_llm import OpenAILLM
from memory_hole.summarization import ChatSummarizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def load_environment() -> dict:
    """
    Load configuration from environment.

    Returns:
        Dict with configuration values
    """
    load_dotenv()

    config = {
        "database_url": os.getenv("DATABASE_URL"),
        "llm_provider": os.getenv("LLM_PROVIDER", "ollama").lower(),
        "ollama_host": os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama2"),
        "openai_api_key": os.getenv("OPENAI_API_KEY"),
        "openai_model": os.getenv("OPENAI_MODEL", "gpt-4"),
        "openai_base_url": os.getenv("OPENAI_BASE_URL"),
        "openai_timeout": float(os.getenv("OPENAI_TIMEOUT", "120.0")),
        "embedding_model": os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text:latest"),
        "batch_size": int(os.getenv("SUMMARIZATION_BATCH_SIZE", "50")),
        "max_summary_tokens": int(os.getenv("SUMMARIZATION_MAX_SUMMARY_TOKENS", "500")),
    }

    if not config["database_url"]:
        print("Error: DATABASE_URL not set in environment", file=sys.stderr)
        sys.exit(1)

    return config


def create_llm(config: dict, model_override: str = None) -> BaseLLM:
    """
    Create LLM instance based on provider configuration.
    
    Args:
        config: Configuration dict from load_environment()
        model_override: Optional model override from command line
        
    Returns:
        BaseLLM instance (OpenAILLM or OllamaLLM)
    """
    if config["llm_provider"] == "openai":
        if not config["openai_api_key"]:
            print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
            sys.exit(1)
        
        model = model_override or config["openai_model"]
        logger.info(f"Using OpenAI: {model}")
        
        return OpenAILLM(
            api_key=config["openai_api_key"],
            model=model,
            base_url=config["openai_base_url"],
            timeout=config["openai_timeout"],
        )
    else:
        # Default to Ollama
        model = model_override or config["ollama_model"]
        logger.info(f"Using Ollama: {model}")
        
        return OllamaLLM(
            base_url=config["ollama_host"],
            model=model,
            timeout="120.0",
        )


async def run_summarization(args: argparse.Namespace, config: dict) -> None:
    """
    Run summarization on unsummarized messages.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        queries = DatabaseQueries(db.get_pool())
        
        llm = create_llm(config, args.model)
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        summarizer = ChatSummarizer(
            db_queries=queries,
            llm=llm,
            embedder=embedder,
        )

        batch_size = args.batch_size or config["batch_size"]

        if args.dry_run:
            # Show what would be summarized
            status = await summarizer.get_status()
            print(f"\nDry run - would summarize:")
            print(f"  Unsummarized messages: {status.unsummarized_messages}")
            print(f"  Batch size: {batch_size}")
            estimated_batches = (status.unsummarized_messages + batch_size - 1) // batch_size
            print(f"  Estimated batches: {estimated_batches}")
            return

        model = args.model or (config["openai_model"] if config["llm_provider"] == "openai" else config["ollama_model"])
        print(f"\nStarting summarization (batch size: {batch_size})...")
        summaries = await summarizer.summarize_unsummarized(
            batch_size=batch_size,
            max_batches=args.max_batches,
            model=model,
        )

        print(f"\n✓ Successfully created {len(summaries)} summaries")

        # Show updated status
        status = await summarizer.get_status()
        print(f"\nCurrent status:")
        print(f"  Total messages: {status.total_messages}")
        print(f"  Summarized: {status.summarized_messages}")
        print(f"  Unsummarized: {status.unsummarized_messages}")
        print(f"  Total summaries: {status.total_summaries}")

    finally:
        await db.close()


async def reindex_all(args: argparse.Namespace, config: dict) -> None:
    """
    Delete all summaries and re-summarize everything.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        queries = DatabaseQueries(db.get_pool())
        
        llm = create_llm(config, args.model)
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        summarizer = ChatSummarizer(
            db_queries=queries,
            llm=llm,
            embedder=embedder,
        )

        # Confirm action
        if not args.yes:
            status = await summarizer.get_status()
            print(f"\n⚠️  WARNING: This will delete all {status.total_summaries} existing summaries")
            print(f"   and re-summarize all {status.total_messages} messages.")
            response = input("\nContinue? (yes/no): ")
            if response.lower() != "yes":
                print("Aborted.")
                return

        batch_size = args.batch_size or config["batch_size"]
        model = args.model or (config["openai_model"] if config["llm_provider"] == "openai" else config["ollama_model"])

        print(f"\nDeleting existing summaries and re-indexing (batch size: {batch_size})...")
        summaries = await summarizer.reindex_all(
            batch_size=batch_size,
            model=model,
        )

        print(f"\n✓ Successfully re-created {len(summaries)} summaries")

        # Show updated status
        status = await summarizer.get_status()
        print(f"\nCurrent status:")
        print(f"  Total messages: {status.total_messages}")
        print(f"  Summarized: {status.summarized_messages}")
        print(f"  Unsummarized: {status.unsummarized_messages}")
        print(f"  Total summaries: {status.total_summaries}")

    finally:
        await db.close()


async def show_status(args: argparse.Namespace, config: dict) -> None:
    """
    Show current summarization status.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        queries = DatabaseQueries(db.get_pool())
        
        llm = create_llm(config)
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        summarizer = ChatSummarizer(
            db_queries=queries,
            llm=llm,
            embedder=embedder,
        )

        status = await summarizer.get_status()

        print("\nChat Summarization Status:")
        print("=" * 50)
        print(f"Total messages:        {status.total_messages}")
        print(f"Summarized messages:   {status.summarized_messages}")
        print(f"Unsummarized messages: {status.unsummarized_messages}")
        print(f"Total summaries:       {status.total_summaries}")
        
        if status.last_summarized_id:
            print(f"Last summarized ID:    {status.last_summarized_id}")
        
        # Calculate progress percentage
        if status.total_messages > 0:
            progress = (status.summarized_messages / status.total_messages) * 100
            print(f"Progress:              {progress:.1f}%")

    finally:
        await db.close()


async def summarize_range(args: argparse.Namespace, config: dict) -> None:
    """
    Summarize a specific range of messages.

    Args:
        args: Command arguments
        config: Configuration dict
    """
    db = Database(config["database_url"])
    await db.connect()

    try:
        queries = DatabaseQueries(db.get_pool())
        
        llm = create_llm(config, args.model)
        embedder = OllamaEmbedder(
            base_url=config["ollama_host"],
            model=config["embedding_model"],
        )

        summarizer = ChatSummarizer(
            db_queries=queries,
            llm=llm,
            embedder=embedder,
        )

        # Get messages in range
        messages = await queries.get_messages_by_id_range(
            args.start_id, args.end_id
        )

        if not messages:
            print(f"No messages found in range {args.start_id}-{args.end_id}")
            return

        print(f"\nFound {len(messages)} messages in range {args.start_id}-{args.end_id}")

        # Create a single batch (we'll summarize the entire range as one)
        from memory_hole.summarization.strategies import MessageBatch
        batch = MessageBatch(
            messages=messages,
            start_id=messages[0].id,
            end_id=messages[-1].id,
            date=messages[0].created_at.date(),
        )

        model = args.model or (config["openai_model"] if config["llm_provider"] == "openai" else config["ollama_model"])
        print(f"Summarizing...")
        summary = await summarizer._summarize_batch(
            batch, model
        )

        print(f"\n✓ Successfully created summary (ID: {summary.id})")
        print(f"\nSummary:")
        print("=" * 50)
        print(summary.summary)

    finally:
        await db.close()


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Chat summarization management tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Summarize all unsummarized messages
  python scripts/summarize_chat.py run

  # Force re-summarization of all messages
  python scripts/summarize_chat.py reindex --yes

  # Show current status
  python scripts/summarize_chat.py status

  # Summarize specific message range
  python scripts/summarize_chat.py range --start-id 100 --end-id 200

  # Dry run to see what would be summarized
  python scripts/summarize_chat.py run --dry-run
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # Run command
    run_parser = subparsers.add_parser("run", help="Summarize unsummarized messages")
    run_parser.add_argument(
        "--batch-size",
        type=int,
        help="Override default batch size",
    )
    run_parser.add_argument(
        "--max-batches",
        type=int,
        help="Maximum number of batches to process",
    )
    run_parser.add_argument(
        "--model",
        help="Override LLM model for summaries",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be summarized without executing",
    )

    # Reindex command
    reindex_parser = subparsers.add_parser(
        "reindex", help="Delete all summaries and re-summarize everything"
    )
    reindex_parser.add_argument(
        "--batch-size",
        type=int,
        help="Override default batch size",
    )
    reindex_parser.add_argument(
        "--model",
        help="Override LLM model for summaries",
    )
    reindex_parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip confirmation prompt",
    )

    # Status command
    status_parser = subparsers.add_parser(
        "status", help="Show current summarization status"
    )

    # Range command
    range_parser = subparsers.add_parser(
        "range", help="Summarize specific message range"
    )
    range_parser.add_argument(
        "--start-id",
        type=int,
        required=True,
        help="Starting message ID (inclusive)",
    )
    range_parser.add_argument(
        "--end-id",
        type=int,
        required=True,
        help="Ending message ID (inclusive)",
    )
    range_parser.add_argument(
        "--model",
        help="Override LLM model for summaries",
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    config = load_environment()

    # Run appropriate command
    if args.command == "run":
        asyncio.run(run_summarization(args, config))
    elif args.command == "reindex":
        asyncio.run(reindex_all(args, config))
    elif args.command == "status":
        asyncio.run(show_status(args, config))
    elif args.command == "range":
        asyncio.run(summarize_range(args, config))


if __name__ == "__main__":
    main()
