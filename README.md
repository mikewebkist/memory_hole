# Memory Hole

A TUI-based AI agent with RAG-powered augmented memory.

## Setup

This project uses [uv](https://github.com/astral-sh/uv) for dependency management.

```bash
# Install dependencies
uv pip install -e .

# Install dev dependencies
uv pip install -e ".[dev]"

# Install HTML conversion support (optional, for URLs and HTML files)
uv pip install -e ".[html]"
```

## Requirements

- Python 3.11+
- PostgreSQL with pgvector extension
- Ollama (for local LLM inference)

## Database Setup

Ensure your PostgreSQL database has the `pgvector` extension enabled:
```sql
CREATE EXTENSION IF NOT EXISTS vector;
```

Initialize the schema using the connection details from your `.env` file:

```bash
python scripts/init_db.py
```

## Configuration

Create a `.env` file in the project root (see `.env.example` for required variables):

```bash
cp .env.example .env
# Edit .env with your database credentials and settings
```

## Usage

```bash
# Start the TUI chat interface
python scripts/chat.py

# Initialize database schema
python scripts/init_db.py

# Manage RAG content
python scripts/manage_rag.py add-file <path>
python scripts/manage_rag.py add-url <url>
python scripts/manage_rag.py list
python scripts/manage_rag.py reindex
```

### TUI Interface

The chat interface includes:
- **Main chat area**: Interactive conversation with the AI
- **Side panel** (right): Shows detailed token usage statistics
  - Total tokens used in current context
  - Breakdown by source (messages, summaries, RAG documents)
  - Message counts and percentages
- **Paste document modal**: Quickly add documents to RAG without saving to filesystem

**Keyboard shortcuts**:
- `Ctrl+P`: Open paste document modal (add documents to RAG)
- `Ctrl+T`: Toggle side panel visibility
- `Ctrl+C` or `Ctrl+Q`: Quit application
- `ESC`: Cancel ongoing LLM generation
- `Enter`: Send message
```

### Supported File Types

The RAG system supports various file types, automatically converting them to Markdown:
- Markdown, plain text, HTML
- Source code files (Python, JavaScript, Java, C++, Rust, Go, etc.)
- URLs (web pages converted from HTML)

See [docs/RAG_DOCUMENT_SUPPORT.md](docs/RAG_DOCUMENT_SUPPORT.md) for the complete list and instructions on adding custom converters.
