# Context Manager - Memory Assembly for LLM Prompts

The Context Manager is responsible for assembling complete context for LLM generation by combining:
1. System prompts
2. Relevant chat summaries (semantic search)
3. Recent chat messages (chronological)
4. RAG documents (semantic search)

All while respecting token budget constraints.

## Architecture

### Token Estimation

The context manager uses `tiktoken` for accurate token counting:
- Uses the `cl100k_base` encoding (GPT-3.5/4 compatible)
- Accounts for message formatting overhead (~4 tokens per message)
- Accounts for message list formatting (~3 tokens total)
- Falls back to simple heuristic (~4 chars/token) if tiktoken fails

This provides accurate token counts that match what most modern LLMs expect.

### Context Assembly Flow

```
User Query
    ↓
[1. System Prompt] → Fixed overhead
    ↓
[2. Semantic Search] → Query embedding
    ↓                      ↓
    ├─→ [Chat Summaries] (semantic)
    └─→ [RAG Documents]  (semantic)
    ↓
[3. Recent Messages] → Chronological, newest last
    ↓
[4. Token Budget Check] → Trim if needed
    ↓
Assembled Context → LLM
```

## Configuration

### Environment Variables

Configure token budgets and retrieval parameters in `.env`:

```bash
# Context manager settings
MAX_TOTAL_TOKENS=4096           # Total context window size
MAX_RECENT_MESSAGES_TOKENS=1500 # Budget for recent messages
MAX_SUMMARY_TOKENS=1000         # Budget for chat summaries
MAX_RAG_TOKENS=1500             # Budget for RAG documents
NUM_SUMMARIES=3                 # Number of relevant summaries
NUM_RAG_CHUNKS=10               # Number of RAG chunks to consider
```

### ContextConfig

Create configuration programmatically:

```python
from memory_hole.context import ContextConfig

# From environment variables
config = ContextConfig.from_env()

# Or manually
config = ContextConfig(
    max_total_tokens=4096,
    max_recent_messages_tokens=1500,
    max_summary_tokens=1000,
    max_rag_tokens=1500,
    num_recent_messages=20,
    num_summaries=3,
    num_rag_chunks=10,
)
```

## Usage

### Basic Usage

```python
from memory_hole.context import ContextManager
from memory_hole.database.connection import Database
from memory_hole.embedder.ollama import OllamaEmbedder

# Initialize components
db = Database(database_url)
await db.connect()

embedder = OllamaEmbedder(base_url="http://localhost:11434")
context_manager = ContextManager(db=db, embedder=embedder)

# Assemble context for a user query
context = await context_manager.assemble_context(
    user_query="What is the meaning of life?",
    system_prompt="You are a helpful AI assistant.",
)

# Use assembled context with LLM
llm_response = await llm.generate(context.messages)
```

### Inspecting Context

The `AssembledContext` object provides detailed statistics:

```python
context = await context_manager.assemble_context(query)

print(f"Total tokens: {context.total_tokens}")
print(f"Recent messages: {context.num_recent_messages} ({context.recent_message_tokens} tokens)")
print(f"Summaries: {context.num_summaries} ({context.summary_tokens} tokens)")
print(f"RAG chunks: {context.num_rag_chunks} ({context.rag_tokens} tokens)")

# Iterate through messages
for msg in context.messages:
    print(f"[{msg.role}] {msg.content[:50]}...")
```

## Token Budget Management

### Budget Allocation Strategy

The context manager allocates tokens across different sources:

1. **System Prompt** (~100 tokens): Fixed overhead
2. **Chat Summaries** (default 1000 tokens): Semantic search results
3. **RAG Documents** (default 1500 tokens): Semantic search results  
4. **Recent Messages** (default 1500 tokens): Chronological history

Total default budget: 4096 tokens (fits most 8K context models)

### Trimming Behavior

When content exceeds budget:

- **Recent Messages**: Trimmed from oldest first, keeps most recent
- **Summaries**: Limited to top-K by similarity score
- **RAG Documents**: Limited to top-K by similarity score

The manager ensures at least one item from each category (if available) before trimming.

### Adjusting Budgets

Balance budgets based on your use case:

**Chat-heavy application** (lots of back-and-forth):
```python
config = ContextConfig(
    max_recent_messages_tokens=2000,  # More chat history
    max_summary_tokens=500,           # Less summaries
    max_rag_tokens=1000,              # Less RAG
)
```

**Document-heavy application** (RAG focus):
```python
config = ContextConfig(
    max_recent_messages_tokens=800,   # Less chat history
    max_summary_tokens=500,           # Less summaries
    max_rag_tokens=2500,              # More RAG documents
)
```

## Integration with TUI

The TUI automatically uses the context manager for all LLM generations:

```python
# In app.py
async def _generate_response_streaming(self):
    # Get last user message
    last_message = await self.queries.get_recent_messages(limit=1)
    
    # Assemble context with memory
    context = await self.context_manager.assemble_context(
        user_query=last_message[-1].content,
        system_prompt=os.getenv("SYSTEM_PROMPT", "..."),
    )
    
    # Stream response with full context
    async for chunk in self.llm.generate_stream(context.messages):
        # Display chunk...
```

## Semantic Search

### Chat Summaries

When summaries have embeddings, the context manager:
1. Generates embedding for current user query
2. Searches summaries by cosine similarity
3. Includes top-K most relevant summaries
4. Formats with metadata (message range, similarity score)

Example summary context:
```
# Previous Conversation Summaries

Summary: (messages 1-50, similarity: 0.85)
User discussed Python programming and async/await patterns...

Summary: (messages 51-100, similarity: 0.78)
Conversation about database optimization and indexing...
```

### RAG Documents

The context manager delegates to `RAGRetrieval`:
1. Generates embedding for current user query
2. Searches document chunks by cosine similarity
3. Includes top-K most relevant chunks
4. Respects token budget

Example RAG context:
```
# Reference Documents

[Document chunk 1 with high relevance]

---

[Document chunk 2 with medium relevance]
```

## Error Handling

The context manager gracefully degrades on errors:

- **Embedding generation fails**: Skips semantic search, uses only recent messages
- **Database query fails**: Returns empty context for that category
- **Token estimation overflow**: Trims to budget, logs warning

Errors are caught and logged, but don't prevent context assembly:

```python
try:
    summary_context = await self._get_summary_context(query)
except Exception:
    # Log error (TODO: add logging)
    summary_context = ""  # Continue without summaries
```

## Performance Considerations

### Optimization Tips

1. **Cache embeddings**: Query embeddings are generated once per request
2. **Limit database queries**: Use appropriate limits for recent messages
3. **Parallel retrieval**: Consider fetching summaries and RAG in parallel (future enhancement)
4. **Index optimization**: Ensure pgvector indexes on embedding columns

### Typical Latency

- Token estimation: <1ms
- Recent messages query: 5-20ms
- Summary search (with embeddings): 50-200ms
- RAG search: 50-200ms
- Total context assembly: 100-400ms

## Testing

### Unit Tests

Test individual components:

```bash
# Test context manager basics
python scripts/test_context.py

# Test integration with database
python scripts/test_integration.py
```

### Manual Testing

Monitor context assembly in TUI logs:

```python
# In TUI, watch for log output:
self.log(
    f"Context assembled: {context.total_tokens} tokens "
    f"({context.num_recent_messages} messages, "
    f"{context.num_summaries} summaries, "
    f"{context.num_rag_chunks} RAG chunks)"
)
```

## Future Enhancements

### Planned Improvements

1. **Smarter token counting**: Integrate `tiktoken` for accurate counts
2. **Parallel retrieval**: Fetch summaries and RAG concurrently
3. **Dynamic budget allocation**: Adjust budgets based on availability
4. **Context caching**: Cache assembled context for repeated queries
5. **Logging integration**: Add structured logging for debugging
6. **Metrics collection**: Track token usage, retrieval latency

### API Extensions

```python
# Possible future features:

# Custom formatting for different sources
context_manager.set_formatter("summary", custom_summary_formatter)

# Priority-based inclusion
context_manager.set_priority(summaries=0.5, rag=0.8, messages=1.0)

# Streaming context assembly
async for partial_context in context_manager.assemble_stream(query):
    # Start LLM generation early with partial context
    pass
```

## Troubleshooting

### Context Too Large

If context exceeds model limits:
1. Reduce `MAX_TOTAL_TOKENS` in `.env`
2. Lower individual category budgets
3. Decrease `NUM_SUMMARIES` and `NUM_RAG_CHUNKS`

### No Summaries in Context

Ensure:
1. Summaries have been generated (run summarization)
2. Summaries have embeddings
3. `NUM_SUMMARIES` > 0 in config

### No RAG Documents in Context

Ensure:
1. Documents have been ingested
2. Documents have embeddings
3. `NUM_RAG_CHUNKS` > 0 in config
4. Query has semantic similarity to documents

### Debug Mode

Enable verbose logging to see what's being included:

```python
# Add to context manager
import logging
logging.basicConfig(level=logging.DEBUG)

# Will show:
# - Query embedding generation
# - Number of results from each search
# - Token counts at each step
# - Trimming decisions
```
