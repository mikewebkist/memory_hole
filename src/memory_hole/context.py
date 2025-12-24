"""Context assembly for LLM prompts with RAG and memory."""

import os
from dataclasses import dataclass
from typing import Optional

import tiktoken

from memory_hole.database.models import SearchResult

from .database.connection import Database

from .database.queries import DatabaseQueries
from .embedder.base import BaseEmbedder
from .llm.base import Message
from .rag.retrieval import RAGRetrieval

# Global tokenizer instance (cl100k_base is used by GPT-3.5/4 and similar models)
_tokenizer = None



def get_tokenizer() -> tiktoken.Encoding:
    """Get or create the global tokenizer instance."""
    global _tokenizer
    if _tokenizer is None:
        # cl100k_base is the encoding used by gpt-3.5-turbo, gpt-4, and similar models
        # This is a good default for most modern LLMs
        _tokenizer = tiktoken.get_encoding("cl100k_base")
    return _tokenizer


def estimate_tokens(text: str) -> int:
    """
    Estimate token count for text using tiktoken.
    
    Uses the cl100k_base encoding which is used by GPT-3.5/4 and is a
    reasonable approximation for most modern LLMs.
    
    Args:
        text: Input text
        
    Returns:
        Accurate token count
    """
    try:
        tokenizer = get_tokenizer()
        return len(tokenizer.encode(text))
    except Exception:
        # Fallback to simple heuristic if tiktoken fails
        return len(text) // 4


def count_message_tokens(messages: list[Message]) -> int:
    """
    Count total tokens in a list of messages.
    
    Uses tiktoken to accurately count tokens including the message formatting
    overhead used by chat models.
    
    Args:
        messages: List of Message objects
        
    Returns:
        Accurate token count
    """
    try:
        tokenizer = get_tokenizer()
        total = 0
        
        for msg in messages:
            # Count tokens in role and content
            total += len(tokenizer.encode(msg.role))
            total += len(tokenizer.encode(msg.content))
            # Add overhead for message formatting (varies by model, ~4 tokens is typical)
            total += 4
        
        # Add overhead for message list formatting (~3 tokens)
        total += 3
        
        return total
    except Exception:
        # Fallback to simple heuristic if tiktoken fails
        total = 0
        for msg in messages:
            total += len(msg.role) // 4 + len(msg.content) // 4 + 10
        return total


@dataclass
class ContextConfig:
    """Configuration for context assembly."""
    
    # Token budget allocation
    max_total_tokens: int = 4096  # Total context window
    max_recent_messages_tokens: int = 1500  # Recent chat messages
    max_summary_tokens: int = 1000  # Chat summaries
    max_rag_tokens: int = 1500  # RAG documents
    system_prompt_tokens: int = 100  # Reserve for system prompt
    
    # Retrieval parameters
    num_recent_messages: int = 20  # Number of recent messages to include
    num_summaries: int = 3  # Number of relevant summaries
    num_rag_chunks: int = 10  # Number of RAG chunks to consider
    rag_similarity_threshold: float = 0.7  # Minimum similarity for RAG
    
    @classmethod
    def from_env(cls) -> "ContextConfig":
        """
        Create ContextConfig from environment variables.
        
        Returns:
            ContextConfig with values from environment or defaults
        """
        return cls(
            max_total_tokens=int(os.getenv("MAX_TOTAL_TOKENS", "4096")),
            max_recent_messages_tokens=int(os.getenv("MAX_RECENT_MESSAGES_TOKENS", "1500")),
            max_summary_tokens=int(os.getenv("MAX_SUMMARY_TOKENS", "1000")),
            max_rag_tokens=int(os.getenv("MAX_RAG_TOKENS", "1500")),
            num_recent_messages=int(os.getenv("MAX_CONTEXT_MESSAGES", "20")),
            num_summaries=int(os.getenv("NUM_SUMMARIES", "3")),
            num_rag_chunks=int(os.getenv("NUM_RAG_CHUNKS", "10")),
        )


@dataclass
class AssembledContext:
    """Assembled context for LLM generation."""
    
    messages: list[Message]  # All messages in context (system + memory + chat)
    total_tokens: int  # Total estimated tokens
    recent_message_tokens: int  # Tokens from recent messages
    summary_tokens: int  # Tokens from summaries
    rag_tokens: int  # Tokens from RAG documents
    num_recent_messages: int  # Number of recent messages included
    num_summaries: int  # Number of summaries included
    num_rag_chunks: int  # Number of RAG chunks included
    rag_results: list[SearchResult]  # RAG search results used


class ContextManager:
    """Manage context assembly for LLM prompts."""
    
    def __init__(
        self,
        db: Database,
        embedder: BaseEmbedder,
        config: Optional[ContextConfig] = None,
    ) -> None:
        """
        Initialize context manager.
        
        Args:
            db: Database connection
            embedder: Embedder for semantic search
            config: Optional configuration (uses defaults if not provided)
        """
        self.db = db
        self.embedder = embedder
        self.config = config or ContextConfig()
        self.queries = DatabaseQueries(db.get_pool())
        self.rag_retrieval = RAGRetrieval(db, embedder)
    
    async def assemble_context(
        self,
        user_query: str,
        system_prompt: Optional[str] = None,
    ) -> AssembledContext:
        """
        Assemble complete context for LLM generation.
        
        Combines:
        1. System prompt
        2. Relevant chat summaries (semantic search on user query)
        3. Recent chat messages
        4. RAG documents (semantic search on user query)
        
        Args:
            user_query: Current user message
            system_prompt: Optional system prompt to prepend
            
        Returns:
            AssembledContext with all context components
        """
        messages: list[Message] = []
        stats = {
            "recent_tokens": 0,
            "summary_tokens": 0,
            "rag_tokens": 0,
            "num_recent": 0,
            "num_summaries": 0,
            "num_rag": 0,
        }
        
        expanded_prompt = system_prompt + "\n" if system_prompt else "You are a retrieval-augmented AI assistant.\n\n"

        # 2. Get relevant chat summaries (semantic search)
        summary_context = await self._get_summary_context(user_query)
        if summary_context:
            stats["summary_tokens"] = estimate_tokens(summary_context)
            # Count summaries from context (approximate)
            stats["num_summaries"] = summary_context.count("Summary:")
            expanded_prompt += "<chat_summary>\n" + summary_context + "\n</chat_summary>\n" + "-" * 20 + "\n"
        
        # 3. Get RAG context (semantic search)
        rag_context, rag_results = await self._get_rag_context(user_query)
        if rag_context:
            stats["rag_tokens"] = estimate_tokens(rag_context)
            stats["num_rag"] = len(rag_results)
            expanded_prompt += "<rag_context>\n" + rag_context + "\n</rag_context>\n" + "-" * 20 + "\n"

        messages.append(Message(role="system", content=expanded_prompt))
        
        # 4. Get recent chat messages (chronological)
        recent_messages = await self._get_recent_messages()
        messages.extend(recent_messages)
        stats["recent_tokens"] = count_message_tokens(recent_messages)
        stats["num_recent"] = len(recent_messages)

        # Finally, add the current user message
        messages.append(Message(role="user", content=user_query, user_prompt=user_query))
                
        # Calculate total tokens
        total_tokens = count_message_tokens(messages)
        
        return AssembledContext(
            messages=messages,
            total_tokens=total_tokens,
            recent_message_tokens=stats["recent_tokens"],
            summary_tokens=stats["summary_tokens"],
            rag_tokens=stats["rag_tokens"],
            num_recent_messages=stats["num_recent"],
            num_summaries=stats["num_summaries"],
            num_rag_chunks=stats["num_rag"],
            rag_results=rag_results
        )
    
    async def _get_summary_context(self, query: str) -> str:
        """
        Get relevant chat summaries for context.
        
        Args:
            query: User query for semantic search
            
        Returns:
            Formatted summary context string
        """
        # Generate query embedding
        try:
            embedding_result = await self.embedder.embed_text(query)
            
            # Search for relevant summaries
            summary_results = await self.queries.search_summaries(
                query_embedding=embedding_result.embedding,
                limit=self.config.num_summaries,
            )
            
            if not summary_results:
                return ""
            
            # Build context from summaries, respecting token budget
            context_parts = ["# Previous Conversation Summaries\n"]
            total_tokens = estimate_tokens(context_parts[0])
            max_tokens = self.config.max_summary_tokens
            
            for summary, similarity in summary_results:
                # Format summary with metadata
                summary_text = (
                    f"\nSummary: (messages {summary.start_message_id}-"
                    f"{summary.end_message_id}, similarity: {similarity:.2f})\n"
                    f"{summary.summary}\n"
                )
                
                summary_tokens = estimate_tokens(summary_text)
                
                if total_tokens + summary_tokens > max_tokens and len(context_parts) > 1:
                    # Budget exceeded and we have at least one summary
                    break
                
                context_parts.append(summary_text)
                total_tokens += summary_tokens
            
            if len(context_parts) == 1:
                # No summaries added
                return ""
            
            return "".join(context_parts)
            
        except Exception:
            # If summarization fails, continue without summaries
            # TODO: Add logging
            return ""
    
    async def _get_rag_context(self, query: str) -> tuple[str, list[SearchResult]]:
        """
        Get relevant RAG documents for context.
        
        Args:
            query: User query for semantic search
            
        Returns:
            Formatted RAG context string
        """
        try:
            # Use RAG retrieval with token budget
            rag_text, rag_results = await self.rag_retrieval.get_context(
                query=query,
                max_tokens=self.config.max_rag_tokens,
                top_k=self.config.num_rag_chunks,
            )
            if not rag_text:
                return ""
            
            # Wrap in clear formatting
            return f"# Reference Documents\n\n{rag_text}", rag_results
            
        except Exception as e:
            # If RAG retrieval fails, continue without RAG
            # TODO: Add logging
            print(f"RAG retrieval failed, continuing without RAG context. Error: {e}")
            return ""
    
    async def _get_recent_messages(self) -> list[Message]:
        """
        Get recent chat messages for context.
        
        Returns:
            List of Message objects, respecting token budget
        """
        # Fetch more than needed so we can trim to budget
        messages = await self.queries.get_recent_messages(
            limit=self.config.num_recent_messages * 2
        )
        
        if not messages:
            return []
        
        # Convert to Message format
        # For recent messages, just use the user_prompt, not
        # the full content, to focus on user intent.
        llm_messages = []
        for msg in messages:
            if msg.role == "user":
                llm_messages.append(
                    Message(
                        role=msg.role, 
                        content=msg.user_prompt or msg.content
                    )    
                )
            else:
                llm_messages.append(
                    Message(
                        role=msg.role, 
                        content=msg.content
                    )    
                )
        
        # Trim to fit token budget, keeping most recent
        max_tokens = self.config.max_recent_messages_tokens
        total_tokens = 0
        trimmed_messages = []
        
        # Work backwards from most recent
        for msg in reversed(llm_messages):
            # Use count_message_tokens for accurate token count including overhead
            msg_tokens = count_message_tokens([msg])
            
            if total_tokens + msg_tokens > max_tokens and trimmed_messages:
                # Budget exceeded and we have at least one message
                break
            
            trimmed_messages.insert(0, msg)
            total_tokens += msg_tokens
        
        if len(trimmed_messages) > 1 and trimmed_messages[0].role == "assistant":
            # If the oldest message is from assistant, drop it to keep user context
            trimmed_messages = trimmed_messages[1:]

        return trimmed_messages
