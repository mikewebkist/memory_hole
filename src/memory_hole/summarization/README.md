# Chat Summarization Module

This module provides automated chat history summarization with semantic embeddings.

## Components

### `summarizer.py`
Main orchestrator class `ChatSummarizer` that handles:
- Summarizing unsummarized messages
- Re-indexing all messages (force rebuild)
- Getting current summarization status
- Batch processing with LLM and embedder integration

### `strategies.py`
Message batching strategies:
- `batch_by_day_and_size()`: Groups messages respecting day boundaries and max batch size
- `MessageBatch`: Data structure representing a batch of messages

### CLI Tool
`scripts/summarize_chat.py` provides commands:
- `run`: Summarize new messages
- `reindex`: Rebuild all summaries
- `status`: Show current state
- `range`: Summarize specific message range

## Usage

```python
from memory_hole.summarization import ChatSummarizer
from memory_hole.database.connection import Database
from memory_hole.llm.ollama import OllamaLLM
from memory_hole.embedder.ollama import OllamaEmbedder

# Initialize components
db = Database(database_url)
await db.connect()

llm = OllamaLLM(model="gemma2:27b")
embedder = OllamaEmbedder(model="nomic-embed-text:latest")

# Create summarizer
summarizer = ChatSummarizer(
    db_queries=db.queries,
    llm=llm,
    embedder=embedder,
)

# Summarize unsummarized messages
summaries = await summarizer.summarize_unsummarized(batch_size=50)

# Get status
status = await summarizer.get_status()
print(f"Total messages: {status.total_messages}")
print(f"Summaries: {status.total_summaries}")
```

## Key Features

- **Day-boundary aware batching**: Never splits batches across days for better contextual coherence
- **Configurable batch sizes**: Adjust granularity vs. processing speed
- **Semantic embeddings**: All summaries are embedded for similarity search
- **Incremental processing**: Only processes new messages since last summarization
- **Error resilience**: Continues processing remaining batches on individual failures
- **Progress logging**: Detailed logs for monitoring

## Configuration

Environment variables (in `.env`):
```bash
SUMMARIZATION_BATCH_SIZE=50              # Messages per batch
SUMMARIZATION_MAX_SUMMARY_TOKENS=500    # Target summary length
OLLAMA_MODEL=gemma2:27b                  # LLM for summaries
OLLAMA_EMBEDDING_MODEL=nomic-embed-text:latest  # Embedding model
```

## Database Schema

Summaries stored in `chat_summaries` table:
```sql
CREATE TABLE chat_summaries (
    id SERIAL PRIMARY KEY,
    summary TEXT NOT NULL,
    start_message_id INTEGER NOT NULL,
    end_message_id INTEGER NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE,
    model VARCHAR(100),
    embedding vector(768)
);
```

## Integration

The `ContextManager` automatically uses summaries when building LLM context:
1. Generates query embedding
2. Searches summaries by cosine similarity
3. Includes top-K relevant summaries in context
4. LLM has access to relevant past conversations

No code changes needed - works automatically once summaries exist!
