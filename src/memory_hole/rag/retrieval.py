"""Retrieval for RAG system."""

from typing import Optional

import tiktoken
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from ..database.connection import Database
from ..database.models import SearchResult
from ..database.queries import DatabaseQueries
from ..embedder.base import BaseEmbedder


class RAGRetrieval:
    """Handle retrieval from RAG system."""

    def __init__(self, db: Database, embedder: BaseEmbedder) -> None:
        """
        Initialize RAG retrieval.

        Args:
            db: Database connection
            embedder: Embedder for query encoding
        """
        self.db = db
        self.embedder = embedder
        self.encoding = tiktoken.get_encoding("cl100k_base")
        
        # Lazy-loaded reranker model
        self._reranker_model = None
        self._reranker_tokenizer = None
        self._reranker_device = None

    async def search(
        self,
        query: str,
        top_k: int = 5,
        similarity_threshold: Optional[float] = None,
    ) -> list[SearchResult]:
        """
        Search for relevant documents using semantic similarity.

        Args:
            query: Search query text
            top_k: Number of results to return
            similarity_threshold: Optional minimum similarity score (0-1)

        Returns:
            List of SearchResult objects ordered by similarity
        """
        # Generate query embedding
        embedding_result = await self.embedder.embed_text(query)
        print(f"Generated embedding for query (dim={len(embedding_result.embedding)})")
        # Search database
        queries = DatabaseQueries(self.db.get_pool())
        results = await queries.search_rag_documents(
            query_embedding=embedding_result.embedding,
            limit=top_k,
        )
        print(f"Retrieved {len(results)} results from RAG search")
        # Filter by threshold if provided
        if similarity_threshold is not None:
            results = [r for r in results if r.similarity >= similarity_threshold]

        return results

    async def get_context(
        self,
        query: str,
        max_tokens: int = 2000,
        top_k: int = 5,
    ) -> tuple[str, list[SearchResult]]:
        """
        Get context text for a query, respecting token budget.

        This retrieves relevant chunks and concatenates them until
        the approximate token limit is reached.

        Args:
            query: Search query
            max_tokens: Approximate maximum tokens to return
            top_k: Maximum number of chunks to consider

        Returns:
            Concatenated context text
        """
        print(f"Retrieving RAG context for query: {query}")
        results = await self.search(query, top_k=top_k*2)
        print(f"  ✓ Found {len(results)} relevant blocks")

        if not results:
            return ""

        results = self.rerank_results(results, query, top_k=top_k)
        print(f"  ✓ Reranked top {len(results)} results")

        context_parts = []
        total_tokens = 0

        for result in results:
            block_text = result.document.block_text
            block_text_tokens = len(self.encoding.encode(block_text))
            if total_tokens + block_text_tokens > max_tokens and context_parts:
                # Budget exceeded and we have at least one chunk
                break
            context_parts.append(block_text)
            total_tokens += block_text_tokens
            print(f"    - Added chunk {result.document.id} ({block_text_tokens} tokens) from {result.document.source_type}:{result.document.source_path} (similarity={result.similarity:.4f}, {result.document.chunk_count} chunks out of {result.document.num_chunks})")
        # Join with double newline for readability
        return "\n---\n\n".join(context_parts), results

    async def get_relevant_sources(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Get unique source documents relevant to query.

        Args:
            query: Search query
            top_k: Maximum number of sources to return

        Returns:
            List of dicts with source_type, source_path, and similarity
        """
        results = await self.search(query, top_k=top_k * 2)  # Get extra to dedupe

        # Deduplicate by source while keeping highest similarity
        seen_sources = {}
        for result in results:
            source_key = (
                result.document.source_type,
                result.document.source_path,
            )

            if source_key not in seen_sources or result.similarity > seen_sources[source_key]["similarity"]:
                seen_sources[source_key] = {
                    "source_type": result.document.source_type,
                    "source_path": result.document.source_path,
                    "similarity": result.similarity,
                }

        # Sort by similarity and limit
        sources = sorted(
            seen_sources.values(),
            key=lambda x: x["similarity"],
            reverse=True,
        )
        return sources[:top_k]


    def _load_reranker(self) -> None:
        """Lazy-load the reranker model and tokenizer."""
        if self._reranker_model is not None:
            return
        
        model_name = "BAAI/bge-reranker-v2-m3"
        print(f"Loading reranker model: {model_name}")
        
        self._reranker_tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._reranker_model = AutoModelForSequenceClassification.from_pretrained(model_name)
        
        # Use GPU if available
        self._reranker_device = "cuda" if torch.cuda.is_available() else "cpu"
        self._reranker_model.to(self._reranker_device)
        self._reranker_model.eval()
        
        print(f"  ✓ Reranker loaded on {self._reranker_device}")

    def rerank(self, search_result: SearchResult, query: str) -> float:
        """
        Rerank a search result using a cross-encoder model.
        
        Uses BAAI/bge-reranker-v2-m3 to compute a more accurate relevance score
        between the query and document chunk.
        
        Args:
            search_result: SearchResult to rerank
            query: Query text to compare against
            
        Returns:
            Relevance score (higher is more relevant)
        """
        self._load_reranker()
        
        # Prepare input pairs for the cross-encoder
        document_text = search_result.document.block_text
        
        # Tokenize the query-document pair
        inputs = self._reranker_tokenizer(
            [query],
            [document_text],
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self._reranker_device) for k, v in inputs.items()}
        
        # Get relevance score
        with torch.no_grad():
            outputs = self._reranker_model(**inputs)
            score = outputs.logits[0][0].item()
        
        return score

    def rerank_results(
        self,
        results: list[SearchResult],
        query: str,
        top_k: Optional[int] = None,
    ) -> list[tuple[SearchResult, float]]:
        """
        Rerank a list of search results using the cross-encoder model.
        
        Args:
            results: List of SearchResult objects to rerank
            query: Query text to compare against
            top_k: Optional limit on number of results to return
            
        Returns:
            List of (SearchResult, rerank_score) tuples, sorted by score descending
        """
        if not results:
            return []
        
        print(f"Reranking {len(results)} search results...")
        
        # Compute rerank scores for all results
        reranked = []
        for result in results:
            score = self.rerank(result, query)
            reranked.append((result, score))
            print(f"  - Document {result.document.id}: similarity={result.similarity:.4f}, rerank_score={score:.4f}")
        
        # Sort by rerank score (descending)
        reranked.sort(key=lambda x: x[1], reverse=True)
        
        # Limit if requested
        if top_k is not None:
            reranked = reranked[:top_k]
        
        return [r[0] for r in reranked]
