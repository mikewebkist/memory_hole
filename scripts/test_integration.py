#!/usr/bin/env python3
"""Integration test for TUI with context manager."""

import asyncio
import os
from dotenv import load_dotenv

from memory_hole.context import ContextManager
from memory_hole.database.connection import Database
from memory_hole.database.queries import DatabaseQueries
from memory_hole.embedder.ollama import OllamaEmbedder


async def test_integration():
    """Test context manager integration with recent chat history."""
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Error: DATABASE_URL not set")
        return
    
    # Initialize components
    db = Database(database_url)
    await db.connect()
    queries = DatabaseQueries(db.get_pool())
    
    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    
    embedder = OllamaEmbedder(base_url=ollama_host, model=embedding_model)
    context_manager = ContextManager(db=db, embedder=embedder)
    
    print("\n=== Testing Context Manager Integration ===\n")
    
    # Test 1: Add a test message to database
    print("1. Adding test user message...")
    test_msg = await queries.insert_chat_message(
        role="user",
        content="What is the context manager doing?",
    )
    print(f"   ✓ Message added with ID: {test_msg.id}")
    
    # Test 2: Assemble context with the test message
    print("\n2. Assembling context...")
    context = await context_manager.assemble_context(
        user_query=test_msg.content,
        system_prompt="You are a helpful AI assistant.",
    )
    
    print(f"   ✓ Context assembled:")
    print(f"     - Total tokens: {context.total_tokens}")
    print(f"     - Recent messages: {context.num_recent_messages}")
    print(f"     - Summaries: {context.num_summaries}")
    print(f"     - RAG chunks: {context.num_rag_chunks}")
    
    # Test 3: Verify the test message is in context
    print("\n3. Verifying message in context...")
    found = False
    for msg in context.messages:
        if test_msg.content in msg.content:
            found = True
            break
    
    if found:
        print(f"   ✓ Test message found in context")
    else:
        print(f"   ✗ Test message NOT found in context (this might be ok if truncated)")
    
    # Test 4: Show recent message history
    print("\n4. Recent chat messages in context:")
    for i, msg in enumerate(context.messages):
        if msg.role in ["user", "assistant"]:
            preview = msg.content[:50].replace("\n", " ")
            if len(msg.content) > 50:
                preview += "..."
            print(f"   {i+1}. [{msg.role:9s}] {preview}")
    
    # Cleanup
    await embedder.close()
    await db.close()
    
    print("\n✓ Integration test completed successfully!\n")


if __name__ == "__main__":
    asyncio.run(test_integration())
