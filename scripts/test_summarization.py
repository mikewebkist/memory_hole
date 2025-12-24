#!/usr/bin/env python3
"""Test script for chat summarization functionality."""

import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from memory_hole.database.models import ChatMessage
from memory_hole.summarization.strategies import batch_by_day_and_size


def create_test_messages(count: int, start_date: datetime, messages_per_day: int = 20) -> list[ChatMessage]:
    """Create test messages spread across multiple days."""
    messages = []
    current_date = start_date
    
    for i in range(count):
        if i > 0 and i % messages_per_day == 0:
            current_date += timedelta(days=1)
        
        msg = ChatMessage(
            id=i + 1,
            role="user" if i % 2 == 0 else "assistant",
            content=f"Test message {i + 1}",
            created_at=current_date + timedelta(hours=i % 24),
            token_count=10,
            model="test",
        )
        messages.append(msg)
    
    return messages


def test_batching():
    """Test the batching strategy."""
    print("Testing batch_by_day_and_size...")
    print("=" * 60)
    
    # Test 1: Simple case - 100 messages across 5 days
    print("\nTest 1: 100 messages across 5 days (20 per day), batch size 50")
    messages = create_test_messages(100, datetime(2024, 1, 1), messages_per_day=20)
    batches = list(batch_by_day_and_size(messages, max_batch_size=50))
    
    print(f"  Created {len(batches)} batches:")
    for i, batch in enumerate(batches, 1):
        print(f"    Batch {i}: {len(batch.messages)} messages, "
              f"IDs {batch.start_id}-{batch.end_id}, date: {batch.date}")
    
    assert len(batches) == 5, f"Expected 5 batches, got {len(batches)}"
    print("  ✓ Test 1 passed")
    
    # Test 2: Messages that exceed batch size in single day
    print("\nTest 2: 60 messages in single day, batch size 25")
    messages = create_test_messages(60, datetime(2024, 1, 1), messages_per_day=60)
    batches = list(batch_by_day_and_size(messages, max_batch_size=25))
    
    print(f"  Created {len(batches)} batches:")
    for i, batch in enumerate(batches, 1):
        print(f"    Batch {i}: {len(batch.messages)} messages, "
              f"IDs {batch.start_id}-{batch.end_id}, date: {batch.date}")
    
    # Should split into 3 batches: 25, 25, 10
    assert len(batches) == 3, f"Expected 3 batches, got {len(batches)}"
    assert len(batches[0].messages) == 25
    assert len(batches[1].messages) == 25
    assert len(batches[2].messages) == 10
    print("  ✓ Test 2 passed")
    
    # Test 3: Small number of messages
    print("\nTest 3: 5 messages in single day, batch size 50")
    messages = create_test_messages(5, datetime(2024, 1, 1), messages_per_day=5)
    batches = list(batch_by_day_and_size(messages, max_batch_size=50))
    
    print(f"  Created {len(batches)} batches:")
    for i, batch in enumerate(batches, 1):
        print(f"    Batch {i}: {len(batch.messages)} messages, "
              f"IDs {batch.start_id}-{batch.end_id}, date: {batch.date}")
    
    assert len(batches) == 1, f"Expected 1 batch, got {len(batches)}"
    assert len(batches[0].messages) == 5
    print("  ✓ Test 3 passed")
    
    # Test 4: Empty list
    print("\nTest 4: Empty message list")
    batches = list(batch_by_day_and_size([], max_batch_size=50))
    assert len(batches) == 0, f"Expected 0 batches, got {len(batches)}"
    print("  ✓ Test 4 passed")
    
    # Test 5: Verify batches don't span days
    print("\nTest 5: Verify batches respect day boundaries")
    messages = create_test_messages(150, datetime(2024, 1, 1), messages_per_day=30)
    batches = list(batch_by_day_and_size(messages, max_batch_size=50))
    
    print(f"  Created {len(batches)} batches:")
    for i, batch in enumerate(batches, 1):
        # Verify all messages in batch are from same day
        dates = set(msg.created_at.date() for msg in batch.messages)
        assert len(dates) == 1, f"Batch {i} spans multiple days: {dates}"
        print(f"    Batch {i}: {len(batch.messages)} messages, date: {batch.date} ✓")
    
    print("  ✓ Test 5 passed")
    
    print("\n" + "=" * 60)
    print("✓ All tests passed!")


if __name__ == "__main__":
    test_batching()
