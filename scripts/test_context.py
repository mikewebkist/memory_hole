#!/usr/bin/env python3
"""Test script for context manager functionality."""

import asyncio
import os
from dotenv import load_dotenv

from memory_hole.context import ContextManager, ContextConfig
from memory_hole.database.connection import Database
from memory_hole.embedder.ollama import OllamaEmbedder


async def test_context_manager():
    """Test context manager basic functionality."""
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Error: DATABASE_URL not set")
        return
    
    # Initialize components
    db = Database(database_url)
    await db.connect()
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    
    embedder = OllamaEmbedder(base_url=ollama_host, model=embedding_model)
    
    # Create context manager with config from environment
    config = ContextConfig.from_env()
    
    context_manager = ContextManager(db=db, embedder=embedder, config=config)
    
    # Test context assembly
    print("\nTesting context assembly...")
    test_query = "i remember reading something about FRIDGE. What did it stand for?"
    
    context = await context_manager.assemble_context(
        user_query=test_query,
        system_prompt="You are a helpful assistant.",
    )
    
    print(f"\n✓ Context assembled successfully!")
    print(f"  Total tokens: {context.total_tokens}")
    print(f"  Recent messages: {context.num_recent_messages} ({context.recent_message_tokens} tokens)")
    print(f"  Summaries: {context.num_summaries} ({context.summary_tokens} tokens)")
    print(f"  RAG chunks: {context.num_rag_chunks} ({context.rag_tokens} tokens)")
    print(f"  Total messages in context: {len(context.messages)}")
    
    # Show message breakdown
    print("\nMessage breakdown:")
    for i, msg in enumerate(context.messages):
        content_preview = msg.content[:60].replace("\n", " ")
        if len(msg.content) > 60:
            content_preview += "..."
        print(f"  {i+1}. [{msg.role}] {content_preview}")
    
    # Verify token budget is respected
    if context.total_tokens <= config.max_total_tokens:
        print(f"\n✓ Token budget respected ({context.total_tokens} <= {config.max_total_tokens})")
    else:
        print(f"\n✗ Token budget exceeded! ({context.total_tokens} > {config.max_total_tokens})")
    
    # Cleanup
    await embedder.close()
    await db.close()
    
    print("\n✓ Test completed successfully!")


if __name__ == "__main__":
    asyncio.run(test_context_manager())
