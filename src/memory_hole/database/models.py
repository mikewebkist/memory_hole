"""Database models."""

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class ChatMessage:
    """Represents a chat message."""

    id: int
    role: str
    content: str
    user_prompt: str
    created_at: datetime
    token_count: Optional[int] = None
    model: Optional[str] = None


@dataclass
class ChatSummary:
    """Represents a chat summary."""

    id: int
    summary: str
    start_message_id: int
    end_message_id: int
    created_at: datetime
    model: Optional[str] = None
    embedding: Optional[list[float]] = None


@dataclass
class RAGDocument:
    """Represents a RAG document chunk."""

    id: int
    source_type: str
    source_path: str
    block_text: str
    num_chunks: int
    original_content: str
    markdown_content: str
    created_at: datetime
    updated_at: datetime
    metadata: dict
    chunk_count: Optional[int] = None


@dataclass
class SearchResult:
    """Represents a search result with similarity score."""

    document: RAGDocument
    similarity: float
