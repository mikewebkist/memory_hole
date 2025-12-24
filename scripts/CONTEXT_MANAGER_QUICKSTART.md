# Context Manager - Quick Start

## Overview

The Context Manager assembles complete context for LLM generation by intelligently combining:
- Recent chat messages (chronological)
- Relevant chat summaries (semantic search)
- Relevant RAG documents (semantic search)
- System prompts

All while respecting configurable token budgets.

## Quick Start

### 1. Configure in `.env`

```bash
# System prompt
SYSTEM_PROMPT="You are a helpful AI assistant with access to your conversation history and reference documents."

# Token budgets (adjust for your model's context window)
MAX_TOTAL_TOKENS=4096
MAX_RECENT_MESSAGES_TOKENS=1500
MAX_SUMMARY_TOKENS=1000
MAX_RAG_TOKENS=1500

# Retrieval parameters
NUM_SUMMARIES=3
NUM_RAG_CHUNKS=10
```

### 2. Use in Code

```python
from memory_hole.context import ContextManager, ContextConfig
from memory_hole.database.connection import Database
from memory_hole.embedder.ollama import OllamaEmbedder

# Initialize
db = Database(database_url)
await db.connect()

embedder = OllamaEmbedder(base_url="http://localhost:11434")

# Load config from environment
config = ContextConfig.from_env()

# Create manager
context_manager = ContextManager(db, embedder, config)

# Assemble context
context = await context_manager.assemble_context(
    user_query="Your user's message",
    system_prompt="You are a helpful assistant.",
)

# Use with LLM
response = await llm.generate(context.messages)
```

### 3. Already Integrated in TUI

The TUI app automatically uses the context manager. Just run:

```bash
python scripts/chat.py
```

Context statistics are logged for debugging:
```
Context assembled: 2554 tokens (30 messages, 0 summaries, 0 RAG chunks)
```

## Testing

```bash
# Basic test
python3 scripts/test_context.py

# Integration test
python3 scripts/test_integration.py

# Comprehensive test
python3 scripts/test_context_comprehensive.py
```

## Budget Tuning

### For Chat-Heavy Apps
```bash
MAX_RECENT_MESSAGES_TOKENS=2000  # More history
MAX_SUMMARY_TOKENS=500           # Less summaries
MAX_RAG_TOKENS=1000              # Less RAG
```

### For Document-Heavy Apps
```bash
MAX_RECENT_MESSAGES_TOKENS=800   # Less history
MAX_SUMMARY_TOKENS=500           # Less summaries
MAX_RAG_TOKENS=2500              # More RAG
```

## How It Works

1. **System Prompt**: Added first (fixed overhead)
2. **Semantic Search**: Query embedding generated once
3. **Summaries**: Top-K by similarity to query
4. **RAG Documents**: Top-K by similarity to query
5. **Recent Messages**: Chronologically, newest last
6. **Budget Check**: Each category respects its token limit

## Troubleshooting

### No summaries in context?
- Run summarization: `python scripts/manage_rag.py --force-reindex`
- Check `NUM_SUMMARIES` > 0 in config

### No RAG documents in context?
- Ingest documents: `python scripts/manage_rag.py add <file>`
- Check `NUM_RAG_CHUNKS` > 0 in config

### Context too large?
- Lower `MAX_TOTAL_TOKENS`
- Lower individual category budgets
- Decrease `NUM_SUMMARIES` and `NUM_RAG_CHUNKS`

## Full Documentation

See [docs/CONTEXT_MANAGER.md](docs/CONTEXT_MANAGER.md) for complete documentation.
