"""Message batching strategies for summarization."""

from dataclasses import dataclass
from datetime import date, datetime
from typing import Iterator

from ..database.models import ChatMessage


@dataclass
class MessageBatch:
    """Represents a batch of messages to be summarized."""

    messages: list[ChatMessage]
    start_id: int
    end_id: int
    date: date


def batch_by_day_and_size(
    messages: list[ChatMessage], max_batch_size: int = 50
) -> Iterator[MessageBatch]:
    """
    Batch messages by day with a maximum size per batch.
    
    Does not allow batches to span across day boundaries. If a day has more
    messages than max_batch_size, it will be split into multiple batches.
    
    Args:
        messages: List of messages to batch (should be in chronological order)
        max_batch_size: Maximum number of messages per batch
        
    Yields:
        MessageBatch objects
    """
    if not messages:
        return
    
    # Group messages by day
    current_day: date | None = None
    current_batch: list[ChatMessage] = []
    
    for msg in messages:
        msg_date = msg.created_at.date()
        
        # If we're starting a new day or batch is full
        if current_day is None:
            current_day = msg_date
            current_batch = [msg]
        elif msg_date != current_day:
            # Day changed - yield current batch and start new one
            if current_batch:
                yield MessageBatch(
                    messages=current_batch,
                    start_id=current_batch[0].id,
                    end_id=current_batch[-1].id,
                    date=current_day,
                )
            current_day = msg_date
            current_batch = [msg]
        elif len(current_batch) >= max_batch_size:
            # Batch is full but still same day - yield and continue
            yield MessageBatch(
                messages=current_batch,
                start_id=current_batch[0].id,
                end_id=current_batch[-1].id,
                date=current_day,
            )
            current_batch = [msg]
        else:
            # Same day, batch not full - add to current batch
            current_batch.append(msg)
    
    # Yield final batch if any
    if current_batch:
        yield MessageBatch(
            messages=current_batch,
            start_id=current_batch[0].id,
            end_id=current_batch[-1].id,
            date=current_day,
        )
