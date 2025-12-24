#!/usr/bin/env python3
"""CLI chat tool that uses the same process as the TUI."""

import asyncio
import os
import sys
from dotenv import load_dotenv

from memory_hole.context import ContextConfig, ContextManager
from memory_hole.database.connection import Database
from memory_hole.database.queries import DatabaseQueries
from memory_hole.embedder.ollama import OllamaEmbedder
from memory_hole.llm.base import BaseLLM
from memory_hole.llm.ollama import OllamaLLM
from memory_hole.llm.openai_llm import OpenAILLM


async def chat_cli(user_prompt: str) -> None:
    """
    Process a chat prompt using the same methods as the TUI.
    
    Args:
        user_prompt: The user's message/question
    """
    load_dotenv()
    
    # Load system prompt from file
    system_prompt_path = os.getenv("SYSTEM_PROMPT", "system_prompt.txt")
    try:
        with open(system_prompt_path, "r") as f:
            system_prompt = f.read().strip()
    except FileNotFoundError:
        print(f"ERROR: System prompt file not found: {system_prompt_path}", file=sys.stderr)
        print(f"Set SYSTEM_PROMPT environment variable or create {system_prompt_path}", file=sys.stderr)
        sys.exit(1)
    
    # Get database URL
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL not set", file=sys.stderr)
        sys.exit(1)
    
    # Initialize database
    db = Database(database_url)
    await db.connect()
    queries = DatabaseQueries(db.get_pool())
    
    # Initialize LLM based on provider
    llm_provider = os.getenv("LLM_PROVIDER", "ollama").lower()

    ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")

    llm: BaseLLM
    if llm_provider == "openai":
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("ERROR: OPENAI_API_KEY not set", file=sys.stderr)
            sys.exit(1)
        
        model = os.getenv("OPENAI_MODEL", "gpt-4")
        base_url = os.getenv("OPENAI_BASE_URL") or None
        timeout = float(os.getenv("OPENAI_TIMEOUT", "120.0"))
        
        llm = OpenAILLM(
            api_key=api_key,
            model=model,
            base_url=base_url,
            timeout=timeout,
        )
        print(f"[Using OpenAI: {model}]", file=sys.stderr)
    else:
        # Default to Ollama   
        ollama_model = os.getenv("OLLAMA_MODEL", "llama2")
     
        llm = OllamaLLM(
            base_url=ollama_host,
            model=ollama_model,
            timeout="120.0",
        )
        print(f"[Using Ollama: {ollama_model}]", file=sys.stderr)
    
    # Initialize embedder
    embedding_model = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
    embedder = OllamaEmbedder(base_url=ollama_host, model=embedding_model)
    
    # Initialize context manager with config from environment
    context_config = ContextConfig.from_env()
    context_manager = ContextManager(
        db=db,
        embedder=embedder,
        config=context_config
    )
    
    try:
        print(f"[USER]: {user_prompt}\n")
        
        # Assemble context using context manager (same as TUI)
        context = await context_manager.assemble_context(
            user_query=user_prompt,
            system_prompt=system_prompt,
        )
        
        # Log context stats to stderr
        print(
            f"[Context: {context.total_tokens} tokens, "
            f"{context.num_recent_messages} messages, "
            f"{context.num_summaries} summaries, "
            f"{context.num_rag_chunks} RAG chunks]",
            file=sys.stderr
        )
        print("-" * 40, file=sys.stderr)
        [print(f"{x} {msg.role}: {msg.content[:35]}", file=sys.stderr) for x, msg in enumerate(context.messages)]
        print("-" * 40, file=sys.stderr)

        # Save user message to database
        user_message = await queries.insert_chat_message(
            role="user",
            content=context.messages[-1].content,
            user_prompt=user_prompt,
        )
        
        # Stream response to STDOUT
        print("[ASSISTANT]: ", end="", flush=True)
        response_chunks = []
        async for chunk in llm.generate_stream(context.messages):
            response_chunks.append(chunk)
            print(chunk, end="", flush=True)
        
        print()  # Newline after response
        
        # Get complete response
        complete_response = "".join(response_chunks)
        
        if not complete_response.strip():
            print("ERROR: Received empty response from LLM", file=sys.stderr)
            sys.exit(1)
        
        # Save assistant response to database
        await queries.insert_chat_message(
            role="assistant",
            content=complete_response,
            user_prompt=user_prompt,
            model=llm.model,
        )
        
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
    
    finally:
        # Cleanup
        await llm.close()
        await embedder.close()
        await db.close()


def main():
    """Main entry point."""
    if len(sys.argv) < 2:
        print("Usage: chat_cli.py <prompt>", file=sys.stderr)
        print("Example: chat_cli.py 'What is Python?'", file=sys.stderr)
        sys.exit(1)
    
    # Join all arguments as the prompt
    user_prompt = " ".join(sys.argv[1:])
    
    asyncio.run(chat_cli(user_prompt))


if __name__ == "__main__":
    main()
