"""Document ingestion for RAG system.

This module handles the core ingestion logic for Markdown content only.
Document format conversions should be handled by the caller.
"""

from typing import Optional

import tiktoken

from ..database.connection import Database
from ..database.queries import DatabaseQueries
from ..embedder.base import BaseEmbedder


class DocumentChunker:
    """Chunk documents with overlap for context preservation using tiktoken."""

    def __init__(self, block_size: int = 1000, chunk_size: int = 256, chunk_overlap: int = 64) -> None:
        """
        Initialize document chunker.

        Args:
            chunk_size: Target size of each chunk in tokens
            chunk_overlap: Number of overlapping tokens between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.block_size = block_size
        print(f"DocumentChunker initialized with block_size={block_size}, chunk_size={chunk_size}, chunk_overlap={chunk_overlap}")
        # Use cl100k_base encoding (used by GPT-3.5/GPT-4)
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def split_text(self, text: str) -> list[str]:
        """
        Split text into paragraphs.

        Args:
            text: Text to split
        Returns:
            List of paragraphs
        """
        blocks = self.block_text(text)
        doc_tree = []
        for block in blocks:
            doc_tree.append({"block": block, "chunks": self.chunk_text(block)})
        return doc_tree

    def block_text(self, text: str) -> list[str]:
        """
        Chunk text into fixed-size blocks without overlap.

        Args:
            text: Text to chunk
        Returns:
            List of text chunks
        """
        # Encode text to tokens
        tokens = self.encoding.encode(text)

        # If text is smaller than chunk size, return as-is
        if len(tokens) <= self.block_size:
            return [text]

        blocks = []
        next_para = ""
        for paragraph in text.split("\n\n"):
            para_tokens = self.encoding.encode(paragraph)
            if len(para_tokens) >= self.block_size:
                blocks.append(paragraph.strip())
            else:
                next_para_tokens = self.encoding.encode(next_para)
                if len(next_para_tokens) + len(para_tokens) + 2 > self.block_size:
                    blocks.append(next_para.strip())
                    next_para = paragraph + "\n\n"
                else:
                    next_para += paragraph + "\n\n"

        if next_para.strip():
            blocks.append(next_para.strip())

        return blocks
    
    def chunk_text(self, text: str) -> list[str]:
        """
        Chunk text with overlap using token-based splitting.

        Args:
            text: Text to chunk

        Returns:
            List of text chunks
        """
        # Encode text to tokens
        tokens = self.encoding.encode(text)

        # If text is smaller than chunk size, return as-is
        if len(tokens) <= self.chunk_size:
            return [text]

        chunks = []

        next_chunk = ""
        for sentence in text.split(". "):
            next_chunk_tokens = self.encoding.encode(next_chunk)
            
            if len(next_chunk_tokens) > self.chunk_size:
                chunks.append(next_chunk.strip())
                next_chunk = ""
                continue

            next_chunk += sentence + ". "

        if next_chunk.strip():
            chunks.append(next_chunk.strip())

        return chunks


class MarkdownIngestion:
    """Handle Markdown document ingestion into RAG system."""

    def __init__(
        self,
        db: Database,
        embedder: BaseEmbedder,
        block_size: int = 1000,
        chunk_size: int = 512,
        chunk_overlap: int = 64,
    ) -> None:
        """
        Initialize Markdown ingestion.

        Args:
            db: Database connection
            embedder: Embedder for generating embeddings
            chunk_size: Target chunk size in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.db = db
        self.embedder = embedder
        self.chunker = DocumentChunker(block_size, chunk_size, chunk_overlap)

    async def ingest_markdown(
        self,
        source_type: str,
        source_path: str,
        markdown_content: str,
        original_content: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> int:
        """
        Ingest Markdown content into RAG system.

        Args:
            source_type: Type of source (file, url)
            source_path: Path to source
            markdown_content: Markdown-formatted content
            original_content: Original content before conversion (optional)
            metadata: Optional metadata

        Returns:
            Number of chunks created
        """
        queries = DatabaseQueries(self.db.get_pool())

        # Delete existing documents from this source
        # XXX: must recursively delete docs, blocks and chunks
        await queries.delete_documents_by_source(source_type, source_path)

        # Use original content if provided, otherwise use markdown
        stored_original = original_content if original_content is not None else markdown_content

        doc_tree = self.chunker.split_text(markdown_content)
        num_blocks = len(doc_tree)
        num_chunks = len([ chunk for block in doc_tree for chunk in block["chunks"] ])


        # Insert original document into DB
        doc_id = await queries.insert_original_document(
            source_type=source_type,
            source_path=source_path,
            original_content=stored_original,
            markdown_content=markdown_content,
            num_blocks=num_blocks,
            num_chunks=num_chunks,
            metadata=metadata,
        )

        for b_idx, block in enumerate(doc_tree):
            # Insert block into database
            block_id = await queries.insert_markdown_block(
                doc_id=doc_id,
                block_index=b_idx,
                num_chunks=len(block["chunks"]),
                block_text=block["block"],
            )

            # Chunk the markdown content
            chunks = block["chunks"]

            # Generate embeddings and store chunks
            for idx, chunk_text in enumerate(chunks):
                # Generate embedding
                embedding_result = await self.embedder.embed_text(chunk_text)

                # Insert chunk into database
                await queries.insert_rag_document(
                    doc_id=doc_id,
                    block_id=block_id,
                    chunk_index=idx,
                    chunk_text=chunk_text,
                    embedding=embedding_result.embedding,
                )

        return num_chunks

    async def reindex_all(self) -> dict[str, int]:
        """
        Reindex all documents in the system.

        This regenerates embeddings for all existing documents using
        their stored markdown content.

        Returns:
            Dict with source paths and chunk counts
        """
        queries = DatabaseQueries(self.db.get_pool())

        # Get all unique sources
        sources = await queries.list_all_sources()

        results = {}

        for source in sources:
            source_type = source["source_type"]
            source_path = source["source_path"]

            # Get first chunk to retrieve stored content
            documents = await queries.get_documents_by_source(source_type, source_path)
            if not documents:
                continue

            # Use stored content from first document
            original_content = documents[0].original_content
            markdown_content = documents[0].markdown_content
            metadata = documents[0].metadata

            # Re-ingest
            try:
                chunk_count = await self.ingest_markdown(
                    source_type=source_type,
                    source_path=source_path,
                    markdown_content=markdown_content,
                    original_content=original_content,
                    metadata=metadata,
                )
                results[source_path] = chunk_count
            except Exception as e:
                # Log error but continue with other sources
                results[source_path] = f"Error: {str(e)}"

        return results
