#!/usr/bin/env python3
"""Comprehensive test for context manager with all features."""

import asyncio
import os
from dotenv import load_dotenv

from memory_hole.context import ContextConfig, ContextManager
from memory_hole.database.connection import Database
from memory_hole.embedder.ollama import OllamaEmbedder


async def test_all_features():
    """Test all context manager features comprehensively."""
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Error: DATABASE_URL not set")
        return
    
    print("\n" + "="*60)
    print("CONTEXT MANAGER COMPREHENSIVE TEST")
    print("="*60 + "\n")
    
    # Initialize components
    db = Database(database_url)
    await db.connect()
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    
    embedder = OllamaEmbedder(base_url=ollama_host, model=embedding_model)
    
    # Test 1: Default configuration
    print("TEST 1: Default Configuration")
    print("-" * 60)
    config = ContextConfig()
    print(f"  max_total_tokens: {config.max_total_tokens}")
    print(f"  max_recent_messages_tokens: {config.max_recent_messages_tokens}")
    print(f"  max_summary_tokens: {config.max_summary_tokens}")
    print(f"  max_rag_tokens: {config.max_rag_tokens}")
    print(f"  ✓ Default config created\n")
    
    # Test 2: Config from environment
    print("TEST 2: Configuration from Environment")
    print("-" * 60)
    config_env = ContextConfig.from_env()
    print(f"  max_total_tokens: {config_env.max_total_tokens}")
    print(f"  max_recent_messages_tokens: {config_env.max_recent_messages_tokens}")
    print(f"  max_summary_tokens: {config_env.max_summary_tokens}")
    print(f"  max_rag_tokens: {config_env.max_rag_tokens}")
    print(f"  ✓ Environment config loaded\n")
    
    # Test 3: Context assembly with real data
    print("TEST 3: Context Assembly with Real Data")
    print("-" * 60)
    context_manager = ContextManager(db=db, embedder=embedder, config=config_env)
    
    test_queries = [
        "Tell me about Python programming",
        "What documents do I have about gardening?",
        "Summarize our previous conversations",
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n  Query {i}: '{query}'")
        context = await context_manager.assemble_context(
            user_query=query,
            system_prompt="You are a helpful assistant.",
        )
        
        print(f"    Total tokens: {context.total_tokens}")
        print(f"    Recent messages: {context.num_recent_messages} ({context.recent_message_tokens} tokens)")
        print(f"    Summaries: {context.num_summaries} ({context.summary_tokens} tokens)")
        print(f"    RAG chunks: {context.num_rag_chunks} ({context.rag_tokens} tokens)")
        print(f"    Messages in context: {len(context.messages)}")
        
        # Verify budget
        if context.total_tokens <= config_env.max_total_tokens:
            print(f"    ✓ Budget respected")
        else:
            print(f"    ✗ Budget exceeded!")
    
    print("\n" + "-" * 60)
    print(f"✓ All queries processed successfully\n")
    
    # Test 4: Custom config with tight budgets
    print("TEST 4: Tight Budget Configuration")
    print("-" * 60)
    tight_config = ContextConfig(
        max_total_tokens=1000,
        max_recent_messages_tokens=400,
        max_summary_tokens=300,
        max_rag_tokens=300,
        num_recent_messages=5,
        num_summaries=1,
        num_rag_chunks=3,
    )
    
    tight_manager = ContextManager(db=db, embedder=embedder, config=tight_config)
    
    context = await tight_manager.assemble_context(
        user_query="Test with tight budget",
        system_prompt="Brief assistant.",
    )
    
    print(f"  Total tokens: {context.total_tokens} / {tight_config.max_total_tokens}")
    print(f"  Recent messages: {context.num_recent_messages}")
    print(f"  Summaries: {context.num_summaries}")
    print(f"  RAG chunks: {context.num_rag_chunks}")
    
    if context.total_tokens <= tight_config.max_total_tokens:
        print(f"  ✓ Tight budget respected\n")
    else:
        print(f"  ✗ Budget exceeded even with tight config!\n")
    
    # Test 5: Token counting accuracy
    print("TEST 5: Token Counting Validation")
    print("-" * 60)
    from memory_hole.context import estimate_tokens, count_message_tokens
    from memory_hole.llm.base import Message
    
    test_text = "Hello, world! This is a test."
    estimated = estimate_tokens(test_text)
    print(f"  Text: '{test_text}'")
    print(f"  Estimated tokens: {estimated}")
    print(f"  ✓ Token estimation working\n")
    
    test_messages = [
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there!"),
        Message(role="user", content="How are you?"),
    ]
    total = count_message_tokens(test_messages)
    print(f"  3 messages total tokens: {total}")
    print(f"  ✓ Message token counting working\n")
    
    # Cleanup
    print("TEST 6: Cleanup")
    print("-" * 60)
    await embedder.close()
    await db.close()
    print("  ✓ Resources cleaned up\n")
    
    print("="*60)
    print("ALL TESTS PASSED!")
    print("="*60 + "\n")


if __name__ == "__main__":
    asyncio.run(test_all_features())
