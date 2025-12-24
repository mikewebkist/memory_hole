"""Database query operations."""

import json
from datetime import datetime
from typing import Optional

import asyncpg
import tiktoken
from pgvector.asyncpg import register_vector

from .models import ChatMessage, ChatSummary, RAGDocument, SearchResult


class DatabaseQueries:
    """Database query operations."""

    def __init__(self, pool: asyncpg.Pool) -> None:
        """
        Initialize database queries.

        Args:
            pool: asyncpg connection pool
        """
        self.pool = pool

    async def _ensure_vector_type(self, conn: asyncpg.Connection) -> None:
        """Register vector type with connection."""
        await register_vector(conn)

    # ===== Chat Messages =====

    async def insert_chat_message(
        self,
        role: str,
        content: str,
        user_prompt: Optional[str] = None,
        token_count: Optional[int] = None,
        model: Optional[str] = None,
    ) -> ChatMessage:
        """
        Insert a new chat message.

        Args:
            role: Message role (user, assistant, system)
            content: Message content
            user_prompt: Original user prompt associated with message
            token_count: Number of tokens in message (calculated if not provided)
            model: Model used to generate message

        Returns:
            Created ChatMessage
        """
        # Calculate token count if not provided
        if token_count is None:
            try:
                encoding = tiktoken.get_encoding("cl100k_base")
                token_count = len(encoding.encode(content))
            except Exception:
                # Fallback to None if tiktoken fails
                token_count = None
        
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO chat_messages (role, content, user_prompt, token_count, model)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id, role, content, user_prompt, created_at, token_count, model
                """,
                role,
                content,
                user_prompt,
                token_count,
                model,
            )
            return ChatMessage(**dict(row))

    async def get_recent_messages(self, limit: int = 50) -> list[ChatMessage]:
        """
        Get recent chat messages.

        Args:
            limit: Maximum number of messages to retrieve

        Returns:
            List of ChatMessage objects in chronological order
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, role, content, user_prompt, created_at, token_count, model
                FROM chat_messages
                ORDER BY created_at DESC
                LIMIT $1
                """,
                limit,
            )
            messages = [ChatMessage(**dict(row)) for row in rows]
            return list(reversed(messages))  # Return in chronological order

    async def get_messages_by_id_range(
        self, start_id: int, end_id: int
    ) -> list[ChatMessage]:
        """
        Get messages by ID range.

        Args:
            start_id: Starting message ID (inclusive)
            end_id: Ending message ID (inclusive)

        Returns:
            List of ChatMessage objects
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, role, content, user_prompt, created_at, token_count, model
                FROM chat_messages
                WHERE id >= $1 AND id <= $2
                ORDER BY created_at ASC
                """,
                start_id,
                end_id,
            )
            return [ChatMessage(**dict(row)) for row in rows]

    async def get_unsummarized_messages(self) -> list[ChatMessage]:
        """
        Get messages that haven't been summarized yet.

        Returns:
            List of ChatMessage objects
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT cm.id, cm.role, cm.content, cm.user_prompt, cm.created_at, cm.token_count, cm.model
                FROM chat_messages cm
                WHERE cm.id > COALESCE(
                    (SELECT MAX(end_message_id) FROM chat_summaries),
                    0
                )
                ORDER BY cm.created_at ASC
                """
            )
            return [ChatMessage(**dict(row)) for row in rows]

    # ===== Chat Summaries =====

    async def insert_chat_summary(
        self,
        summary: str,
        start_message_id: int,
        end_message_id: int,
        model: Optional[str] = None,
        embedding: Optional[list[float]] = None,
    ) -> ChatSummary:
        """
        Insert a new chat summary.

        Args:
            summary: Summary text
            start_message_id: First message ID in summary
            end_message_id: Last message ID in summary
            model: Model used to generate summary
            embedding: Vector embedding of summary

        Returns:
            Created ChatSummary
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            row = await conn.fetchrow(
                """
                INSERT INTO chat_summaries (summary, start_message_id, end_message_id, model, embedding)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id, summary, start_message_id, end_message_id, created_at, model, embedding
                """,
                summary,
                start_message_id,
                end_message_id,
                model,
                embedding,
            )
            result = dict(row)
            if result["embedding"] is not None:
                result["embedding"] = list(result["embedding"])
            return ChatSummary(**result)

    async def get_recent_summaries(self, limit: int = 10) -> list[ChatSummary]:
        """
        Get recent chat summaries.

        Args:
            limit: Maximum number of summaries to retrieve

        Returns:
            List of ChatSummary objects
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            rows = await conn.fetch(
                """
                SELECT id, summary, start_message_id, end_message_id, created_at, model, embedding
                FROM chat_summaries
                ORDER BY created_at DESC
                LIMIT $1
                """,
                limit,
            )
            summaries = []
            for row in rows:
                result = dict(row)
                if result["embedding"] is not None:
                    result["embedding"] = list(result["embedding"])
                summaries.append(ChatSummary(**result))
            return list(reversed(summaries))  # Return in chronological order

    async def search_summaries(
        self, query_embedding: list[float], limit: int = 5
    ) -> list[tuple[ChatSummary, float]]:
        """
        Search summaries by embedding similarity.

        Args:
            query_embedding: Query vector
            limit: Maximum number of results

        Returns:
            List of (ChatSummary, similarity_score) tuples
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            rows = await conn.fetch(
                """
                SELECT 
                    id, summary, start_message_id, end_message_id, created_at, model, embedding,
                    1 - (embedding <=> $1) AS similarity
                FROM chat_summaries
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> $1
                LIMIT $2
                """,
                query_embedding,
                limit,
            )
            results = []
            for row in rows:
                result = dict(row)
                similarity = result.pop("similarity")
                if result["embedding"] is not None:
                    result["embedding"] = list(result["embedding"])
                results.append((ChatSummary(**result), similarity))
            return results

    async def delete_all_summaries(self) -> int:
        """
        Delete all chat summaries.

        Returns:
            Number of summaries deleted
        """
        async with self.pool.acquire() as conn:
            result = await conn.execute("DELETE FROM chat_summaries")
            # Parse "DELETE n" to get count
            return int(result.split()[-1])

    # ===== RAG Documents =====
    async def insert_original_document(
        self,
        source_type: str,
        source_path: str,
        original_content: str,
        markdown_content: str,
        num_blocks: int,
        num_chunks: int,
        metadata: dict,
    ) -> int:
        """
        Insert a new original document.
        Args:
            source_type: Type of source (file, url)
            source_path: Path to source
            original_content: Original content before conversion
            markdown_content: Markdown-formatted content
            num_blocks: Number of blocks in document
            num_chunks: Number of chunks in document
            metadata: Additional metadata
        Returns:
            Document ID
        """

        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            row = await conn.fetchrow(
                """
                INSERT INTO documents 
                (source_type, source_path, original_content, markdown_content,
                 num_blocks, num_chunks, metadata)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                RETURNING id
                """,
                source_type,
                source_path,
                original_content,
                markdown_content,
                num_blocks,
                num_chunks,
                json.dumps(metadata or {}),
            )
            return row["id"] 
        
    async def insert_markdown_block(
        self,
        doc_id: int,
        block_index: int,
        num_chunks: int,
        block_text: str,
    ) -> int:
        """
        Insert a new document BLOCK.

        Args:
            doc_id: ID of the original document
            block_index: Index of the block
            num_chunks: Total number of chunks in the block
            block_text: Text of the block

        Returns:
            Block ID
        """
        print(f"Inserting block for doc_id={doc_id}, block_index={block_index}, num_chunks={num_chunks}")
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            row = await conn.fetchrow(
                """
                INSERT INTO document_blocks 
                (doc_id, num_chunks, block_text)
                VALUES ($1, $2, $3)
                RETURNING id
                """,
                doc_id,
                num_chunks,
                block_text,
            )
            return row["id"] 
        
    async def insert_rag_document(
        self,
        doc_id: int,
        block_id: int,
        chunk_index: int,
        chunk_text: str,
        embedding: list[float],
    ) -> int:
        """
        Insert a new RAG document chunk.

        Args:
            doc_id: ID of the original document
            block_id: ID of the block this chunk belongs to
            chunk_index: Index of this chunk
            chunk_text: Text of this chunk
            embedding: Vector embedding
            metadata: Additional metadata

        Returns:
            Created RAGDocument
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            row = await conn.fetchrow(
                """
                INSERT INTO rag_chunks 
                (doc_id, block_id, chunk_text, chunk_index, embedding)
                VALUES ($1, $2, $3, $4, $5)
                RETURNING id
                """,
                doc_id,
                block_id,
                chunk_text,
                chunk_index,
                embedding,
            )
            return row["id"]

    async def search_rag_documents(
        self, query_embedding: list[float], limit: int = 5
    ) -> list[SearchResult]:
        """
        Search RAG documents by embedding similarity.

        Args:
            query_embedding: Query vector
            limit: Maximum number of results

        Returns:
            List of SearchResult objects
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            rows = await conn.fetch(
                """
                SELECT 
                    b.id, d.source_type, d.source_path, b.block_text, b.num_chunks,
                    d.original_content, d.markdown_content, d.created_at, d.updated_at, d.metadata,
                    MAX(1 - (c.embedding <=> $1)) AS similarity, count(c.id) AS chunk_count
                FROM rag_chunks c, document_blocks b, documents d
                WHERE c.block_id = b.id AND b.doc_id = d.id
                GROUP BY 
                    b.id, d.source_type, d.source_path, b.block_text, b.num_chunks, 
                    d.original_content, d.markdown_content, d.created_at, d.updated_at, d.metadata
                ORDER BY similarity DESC
                LIMIT $2
                """,
                query_embedding,
                limit,
            )
            results = []
            for row in rows:
                result = dict(row)
                similarity = result.pop("similarity")
                result["metadata"] = result["metadata"] or {}
                document = RAGDocument(**result)
                results.append(SearchResult(document=document, similarity=similarity))
            return results

    async def get_documents_by_source(
        self, source_type: str, source_path: str
    ) -> list[RAGDocument]:
        """
        Get all document chunks from a specific source.

        Args:
            source_type: Type of source (file, url)
            source_path: Path to source

        Returns:
            List of RAGDocument objects
        """
        async with self.pool.acquire() as conn:
            await self._ensure_vector_type(conn)

            rows = await conn.fetch(
                """
                SELECT 
                    d.id, d.source_type, d.source_path, d.original_content,d.markdown_content,
                    d.created_at, d.updated_at, d.metadata
                FROM documents d
                WHERE d.source_type = $1 AND d.source_path = $2
                """,
                source_type,
                source_path,
            )
            documents = []
            for row in rows:
                result = dict(row)
                result["metadata"] = result["metadata"] or {}
                result["block_text"] = ""  # Placeholder, as block_text is not in this query
                documents.append(RAGDocument(**result))
            return documents

    async def delete_documents_by_source(
        self, source_type: str, source_path: str
    ) -> int:
        """
        Delete all document chunks from a specific source.

        Args:
            source_type: Type of source (file, url)
            source_path: Path to source

        Returns:
            Number of documents deleted
        """
        async with self.pool.acquire() as conn:
            # First, get the document IDs to delete
            doc_rows = await conn.fetch(
                """
                SELECT id FROM documents
                WHERE source_type = $1 AND source_path = $2
                """,
                source_type,
                source_path,
            )
            doc_ids = [row["id"] for row in doc_rows]
            
            if not doc_ids:
                return 0
            
            # Delete chunks for these documents
            await conn.execute(
                """
                DELETE FROM rag_chunks
                WHERE doc_id = ANY($1)
                """,
                doc_ids,
            )
            
            # Delete blocks for these documents
            await conn.execute(
                """
                DELETE FROM document_blocks
                WHERE doc_id = ANY($1)
                """,
                doc_ids,
            )
            
            # Finally, delete the documents themselves
            result = await conn.execute(
                """
                DELETE FROM documents
                WHERE source_type = $1 AND source_path = $2
                """,
                source_type,
                source_path,
            )
            # Parse "DELETE n" to get count
            return int(result.split()[-1])

    async def list_all_sources(self) -> list[dict]:
        """
        List all unique sources with their chunk counts.

        Returns:
            List of dicts with source_type, source_path, chunk_count, updated_at
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT 
                    d.source_type,
                    d.source_path,
                    COUNT(c.id) as chunk_count,
                    MAX(d.updated_at) as updated_at
                FROM documents d
                LEFT JOIN document_blocks b ON d.id = b.doc_id
                LEFT JOIN rag_chunks c ON b.id = c.block_id
                GROUP BY d.source_type, d.source_path
                ORDER BY updated_at DESC
                """
            )
            return [dict(row) for row in rows]
