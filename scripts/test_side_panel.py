#!/usr/bin/env python3
"""Test script for side panel and token usage widget."""

from memory_hole.context import AssembledContext
from memory_hole.llm.base import Message
from memory_hole.tui.widgets import TokenUsageWidget


def test_token_usage_widget():
    """Test the TokenUsageWidget rendering."""
    print("Testing TokenUsageWidget")
    print("=" * 60)
    
    # Create a mock context
    messages = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="system", content="# Previous summaries here"),
        Message(role="system", content="# RAG documents here"),
        Message(role="user", content="Hello"),
        Message(role="assistant", content="Hi there!"),
    ]
    
    context = AssembledContext(
        messages=messages,
        total_tokens=1500,
        recent_message_tokens=600,
        summary_tokens=400,
        rag_tokens=500,
        num_recent_messages=10,
        num_summaries=2,
        num_rag_chunks=5,
    )
    
    # Create widget and update it
    widget = TokenUsageWidget()
    widget.update_context(context)
    
    print("\n✓ TokenUsageWidget created and updated")
    print(f"  Total tokens: {context.total_tokens}")
    print(f"  Recent messages: {context.num_recent_messages} ({context.recent_message_tokens} tokens)")
    print(f"  Summaries: {context.num_summaries} ({context.summary_tokens} tokens)")
    print(f"  RAG chunks: {context.num_rag_chunks} ({context.rag_tokens} tokens)")
    
    # Test with different context
    context2 = AssembledContext(
        messages=messages,
        total_tokens=2500,
        recent_message_tokens=1800,
        summary_tokens=300,
        rag_tokens=400,
        num_recent_messages=25,
        num_summaries=3,
        num_rag_chunks=8,
    )
    
    widget.update_context(context2)
    print("\n✓ Widget updated with new context")
    print(f"  Total tokens: {context2.total_tokens}")
    print(f"  Recent messages: {context2.num_recent_messages} ({context2.recent_message_tokens} tokens)")
    
    # Test with no context
    widget2 = TokenUsageWidget()
    print("\n✓ Widget created without context (should show placeholder)")
    
    print("\n" + "=" * 60)
    print("✓ All TokenUsageWidget tests passed!")
    print("\nTo see the side panel in action:")
    print("  python scripts/chat.py")


if __name__ == "__main__":
    test_token_usage_widget()
