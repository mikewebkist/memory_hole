#!/usr/bin/env python3
"""Visual demonstration of the side panel layout."""

print("""
Memory Hole TUI - Side Panel Layout
====================================

┌─ Memory Hole ──────────────────────────────────────────────────────────────────┐
│ RAG-powered AI Chat                                                            │
├────────────────────────────────────────────────┬───────────────────────────────┤
│                                                │ 📊 Token Usage                │
│ You: Hello, how are you?                       │                               │
│                                                │ Total: 1,234 tokens           │
│ Assistant: I'm doing well, thank you! How     │                               │
│ can I help you today?                          │ Breakdown:                    │
│                                                │   💬 Recent msgs: 15 msgs,    │
│ You: Can you summarize our previous           │      750 tokens (61%)         │
│ conversation?                                  │   📝 Summaries: 2 items,      │
│                                                │      234 tokens (19%)         │
│ Assistant: Certainly! In our previous         │   📚 RAG docs: 5 chunks,      │
│ discussions, we covered...                     │      250 tokens (20%)         │
│                                                │                               │
│                                                │ Messages in context: 18       │
│                                                │                               │
│                                                │                               │
│                                                │                               │
│                                                │                               │
│ [Type a message...]                            │                               │
├────────────────────────────────────────────────┴───────────────────────────────┤
│ ^C/^Q Quit  ESC Cancel  ^T Toggle Panel                                       │
└────────────────────────────────────────────────────────────────────────────────┘

Features:
---------
✓ Right-hand side panel with token usage statistics
✓ Real-time updates after each LLM generation
✓ Detailed breakdown by source (messages, summaries, RAG)
✓ Visual percentages and emoji indicators
✓ Toggle visibility with Ctrl+T
✓ Expandable for future widgets (metrics, status, etc.)

The side panel provides immediate visibility into how your context
is being used, helping you understand token distribution and optimize
your configuration settings.
""")
