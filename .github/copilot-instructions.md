# Memory Hole - Copilot Instructions

## Project Overview

Memory Hole is a TUI-based AI agent with RAG-powered augmented memory. It provides a long-running chat interface with semantic memory through vector embeddings and periodic summarization.

## Tech Stack

- **Language**: Python 3.11+
- **TUI Framework**: Textual (async/await based)
- **Database**: PostgreSQL with pgvector extension
- **LLM Provider**: Ollama (local inference)
- **HTTP Client**: httpx (async)
- **Database Driver**: asyncpg

## Architecture Principles

1. **Pluggable Design**: LLMs and embedders use abstract base classes for easy swapping
2. **Loose Coupling**: TUI layer separated from business logic to enable future webapp implementation
3. **Async-First**: All I/O operations (DB, HTTP, LLM) use async/await
4. **Avoid Overengineering**: For non-interactive tools (scripts), sync code is preferred for simplicity.
5. **Single Source of Truth**: PostgreSQL stores all data (chat logs, summaries, RAG documents, vectors)

## Code Organization

```
src/memory_hole/
├── tui/           # Textual-based user interface
├── rag/           # Document ingestion, chunking, retrieval
├── llm/           # LLM interface and Ollama implementation
├── embedder/      # Embedding interface and implementations
├── database/      # Database models, queries, migrations
└── cli/           # CLI tools for RAG management
```

## Coding Standards

### Python Style
- Use type hints for all function signatures
- Prefer dataclasses for data structures
- Follow PEP 8 with line length of 100 characters
- Use descriptive variable names (no single-letter except loop indices)

### Async Patterns
- Use `async with` for resource management (DB connections, HTTP sessions)
- Use `asyncio.gather()` for concurrent operations
- Never use blocking I/O in async functions
- Use connection pooling for database access

### Database
- Use pgvector for all vector operations (no ChromaDB)
- Use parameterized queries to prevent SQL injection
- Implement proper connection pooling with asyncpg
- Store embeddings as `vector` type columns

### Error Handling
- Use specific exceptions, avoid bare `except:`
- Log errors with context before raising
- Provide user-friendly error messages in TUI
- Gracefully handle LLM/network failures

### LLM Integration
- Stream responses when possible for better UX
- Implement retry logic with exponential backoff
- Make all LLM calls cancellable
- Track token usage for monitoring

## Key Features

### Chat Summarization
- Runs nightly (configurable schedule)
- Can be triggered manually via CLI `--force-reindex`
- Summaries stored in `chat_summaries` table
- Old messages remain in DB for re-summarization if needed

### RAG System
- Chunk documents with overlap for context preservation
- Generate embeddings using Ollama embedding models
- Store in pgvector with cosine similarity search
- Support files and URLs as input sources

### Memory Architecture
- **Short-term**: Recent chat messages (last N messages in context)
- **Medium-term**: Summaries of older conversations
- **Long-term**: RAG-indexed documents retrieved via semantic search

## Testing Considerations
- Mock Ollama API calls in tests
- Use test database with pgvector extension
- Test TUI widgets in isolation
- Verify proper connection cleanup

## Environment Configuration
- Read settings from `.env` file
- Support environment variable overrides
- Never commit `.env` to version control
- Document all required variables in `.env.example`

## Dependencies to Avoid
- LangChain (too heavyweight, prefer direct Ollama API)
- ChromaDB (using pgvector instead)
- SQLAlchemy (use asyncpg directly for simplicity)
- Synchronous HTTP libraries (use httpx async)
