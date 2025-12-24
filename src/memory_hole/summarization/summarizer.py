"""Chat summarization orchestrator."""

import asyncio
import logging
from dataclasses import dataclass
from typing import Optional

from ..context import estimate_tokens
from ..database.models import ChatMessage, ChatSummary
from ..database.queries import DatabaseQueries
from ..embedder.base import BaseEmbedder
from ..llm.base import BaseLLM, Message
from .strategies import MessageBatch, batch_by_day_and_size

logger = logging.getLogger(__name__)


@dataclass
class SummarizationStatus:
    """Status of chat summarization."""

    total_messages: int
    summarized_messages: int
    unsummarized_messages: int
    total_summaries: int
    last_summarized_id: Optional[int] = None


SUMMARY_PROMPT_TEMPLATE = """You are summarizing a conversation between a user and an AI assistant.
Below are {count} consecutive messages from {date}.

Please create a concise summary that captures:
- Main topics discussed
- Key questions asked and answers provided
- Important facts or information exchanged
- Any decisions or action items
- If the user explicitly defines a term or corrects the AI assistant, include that as a fact in the summary for future reference

Keep the summary clear and focused on the conclusion of the conversation. Use bullet points for clarity.

MESSAGES:
{messages}

SUMMARY:"""


class ChatSummarizer:
    """Orchestrates chat history summarization."""

    def __init__(
        self,
        db_queries: DatabaseQueries,
        llm: BaseLLM,
        embedder: BaseEmbedder,
    ) -> None:
        """
        Initialize chat summarizer.

        Args:
            db_queries: Database queries interface
            llm: LLM for generating summaries
            embedder: Embedder for generating summary embeddings
        """
        self.db = db_queries
        self.llm = llm
        self.embedder = embedder

    def _format_messages_for_summary(self, messages: list[ChatMessage]) -> str:
        """Format messages into readable text for summarization."""
        lines = []
        for msg in messages:
            # Skip system messages in the summary
            if msg.role == "system":
                continue
            
            role_label = "User" if msg.role == "user" else "Assistant"
            timestamp = msg.created_at.strftime("%H:%M:%S")
            lines.append(f"[{timestamp}] {role_label}: {msg.content}")
        
        return "\n\n".join(lines)

    async def _generate_summary(
        self, batch: MessageBatch, model: Optional[str] = None
    ) -> str:
        """
        Generate summary for a batch of messages.

        Args:
            batch: Message batch to summarize
            model: Optional model name override

        Returns:
            Summary text
        """
        messages_text = self._format_messages_for_summary(batch.messages)
        prompt = SUMMARY_PROMPT_TEMPLATE.format(
            count=len(batch.messages),
            date=batch.date.strftime("%Y-%m-%d"),
            messages=messages_text,
        )

        logger.info(
            f"Generating summary for batch {batch.start_id}-{batch.end_id} "
            f"({len(batch.messages)} messages from {batch.date})"
        )

        response = await self.llm.generate(
            messages=[Message(role="user", content=prompt)],
            temperature=0.3,  # Lower temperature for more focused summaries
            max_tokens=500,
        )

        return response.content.strip()

    async def _generate_embedding(self, summary_text: str) -> list[float]:
        """
        Generate embedding for a summary.

        Args:
            summary_text: Summary text

        Returns:
            Embedding vector
        """
        result = await self.embedder.embed_text(summary_text)
        return result.embedding

    async def _summarize_batch(
        self, batch: MessageBatch, model: Optional[str] = None
    ) -> ChatSummary:
        """
        Summarize a single batch of messages.

        Args:
            batch: Message batch to summarize
            model: Optional model name override

        Returns:
            Created ChatSummary
        """
        # Generate summary
        summary_text = await self._generate_summary(batch, model)
        
        logger.info(
            f"Generated summary ({estimate_tokens(summary_text)} tokens) "
            f"for messages {batch.start_id}-{batch.end_id}"
        )

        # Generate embedding
        try:
            embedding = await self._generate_embedding(summary_text)
            logger.info(f"Generated embedding for summary")
        except Exception as e:
            logger.warning(f"Failed to generate embedding: {e}. Storing summary without embedding.")
            embedding = None

        # Store in database
        chat_summary = await self.db.insert_chat_summary(
            summary=summary_text,
            start_message_id=batch.start_id,
            end_message_id=batch.end_id,
            model=model,
            embedding=embedding,
        )

        logger.info(f"Stored summary with ID {chat_summary.id}")
        return chat_summary

    async def summarize_unsummarized(
        self,
        batch_size: int = 50,
        max_batches: Optional[int] = None,
        model: Optional[str] = None,
    ) -> list[ChatSummary]:
        """
        Summarize messages that haven't been summarized yet.

        Args:
            batch_size: Maximum messages per batch
            max_batches: Optional limit on number of batches to process
            model: Optional model name override

        Returns:
            List of created ChatSummary objects
        """
        logger.info("Starting summarization of unsummarized messages")

        # Get unsummarized messages
        messages = await self.db.get_unsummarized_messages()
        
        if not messages:
            logger.info("No unsummarized messages found")
            return []

        logger.info(f"Found {len(messages)} unsummarized messages")

        # Batch messages
        batches = list(batch_by_day_and_size(messages, batch_size))
        
        if max_batches:
            batches = batches[:max_batches]

        logger.info(f"Created {len(batches)} batches to summarize")

        # Summarize each batch
        summaries = []
        for i, batch in enumerate(batches, 1):
            try:
                logger.info(f"Processing batch {i}/{len(batches)}")
                summary = await self._summarize_batch(batch, model)
                summaries.append(summary)
            except Exception as e:
                logger.error(
                    f"Failed to summarize batch {batch.start_id}-{batch.end_id}: {e}",
                    exc_info=True,
                )
                # Continue with next batch instead of failing completely
                continue

        logger.info(
            f"Summarization complete: {len(summaries)}/{len(batches)} batches successful"
        )
        return summaries

    async def reindex_all(
        self,
        batch_size: int = 50,
        model: Optional[str] = None,
    ) -> list[ChatSummary]:
        """
        Delete all summaries and re-summarize all messages.

        Args:
            batch_size: Maximum messages per batch
            model: Optional model name override

        Returns:
            List of created ChatSummary objects
        """
        logger.info("Starting full re-indexing of chat history")

        # Delete all existing summaries
        await self.db.delete_all_summaries()
        logger.info("Deleted all existing summaries")

        # Now summarize everything
        return await self.summarize_unsummarized(batch_size=batch_size, model=model)

    async def get_status(self) -> SummarizationStatus:
        """
        Get current summarization status.

        Returns:
            SummarizationStatus with current state
        """
        # Get all messages count
        all_messages = await self.db.get_recent_messages(limit=999999)
        total_messages = len(all_messages)

        # Get unsummarized messages
        unsummarized = await self.db.get_unsummarized_messages()
        unsummarized_count = len(unsummarized)

        # Get summaries
        summaries = await self.db.get_recent_summaries(limit=999999)
        total_summaries = len(summaries)

        # Calculate summarized count
        summarized_count = total_messages - unsummarized_count

        # Get last summarized ID
        last_id = None
        if summaries:
            last_id = max(s.end_message_id for s in summaries)

        return SummarizationStatus(
            total_messages=total_messages,
            summarized_messages=summarized_count,
            unsummarized_messages=unsummarized_count,
            total_summaries=total_summaries,
            last_summarized_id=last_id,
        )
