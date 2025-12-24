#!/usr/bin/env python3
"""Demonstration of the paste document feature."""

print("""
Memory Hole - Paste Document Feature
=====================================

The paste document modal allows you to quickly add content to your RAG system
without saving it to the filesystem first.

Usage:
------
1. Press Ctrl+P in the TUI to open the paste modal
2. Enter an optional title for your document
3. Paste or type your document content in the text area
4. Click "Submit" or press Ctrl+S to ingest the document
5. Click "Cancel" or press Escape to close without ingesting

Features:
---------
✓ Large text area for pasting documents
✓ Optional title field (auto-generates if empty)
✓ Direct integration with RAG ingestion system
✓ No filesystem location required
✓ Immediate availability for semantic search
✓ Metadata includes paste timestamp and source

Example Workflow:
-----------------

┌─ Paste Document Modal ─────────────────────────────────────────────┐
│ 📄 Paste Document                                                   │
│ Enter a title and paste your document content below:                │
│                                                                      │
│ [Meeting Notes 2025-12-16                                    ]      │
│                                                                      │
│ ┌─────────────────────────────────────────────────────────────┐    │
│ │ # Team Meeting - Q4 Planning                                │    │
│ │                                                              │    │
│ │ ## Attendees                                                 │    │
│ │ - Alice (Product)                                            │    │
│ │ - Bob (Engineering)                                          │    │
│ │ - Carol (Design)                                             │    │
│ │                                                              │    │
│ │ ## Discussion Points                                         │    │
│ │ 1. Feature prioritization for Q1                            │    │
│ │ 2. Resource allocation                                       │    │
│ │ 3. Timeline adjustments                                      │    │
│ │                                                              │    │
│ │ ## Action Items                                              │    │
│ │ - Alice: Draft product roadmap                              │    │
│ │ - Bob: Technical feasibility analysis                        │    │
│ │ - Carol: UI mockups for top features                        │    │
│ └─────────────────────────────────────────────────────────────┘    │
│                                                                      │
│                    [ Submit ]  [ Cancel ]                            │
└──────────────────────────────────────────────────────────────────────┘

After submission:
-----------------
✓ Document is chunked and embedded
✓ Stored in RAG system as source_type='paste'
✓ Source path: 'paste://Meeting Notes 2025-12-16'
✓ Immediately available for semantic search
✓ Can be queried in future conversations

Use Cases:
----------
• Meeting notes and summaries
• Email content you want to reference
• Code snippets and examples
• Research findings and excerpts
• Technical documentation
• Project specifications
• Personal notes and reminders

Benefits:
---------
• No need to save files to disk
• Quick ad-hoc document addition
• Perfect for temporary or one-off content
• Streamlined workflow within the TUI
• Preserves context for future conversations

Technical Details:
------------------
• Uses same ingestion pipeline as file/URL imports
• Chunks using tiktoken (configurable size/overlap)
• Generates embeddings via Ollama
• Stores in PostgreSQL with pgvector
• Metadata includes:
  - pasted_at: timestamp
  - title: user-provided or auto-generated
  - source: 'manual_paste'

Try it out:
-----------
1. Run: python scripts/chat.py
2. Press: Ctrl+P
3. Paste: Any document content
4. Submit: Watch it get ingested!
5. Chat: Ask questions about your pasted content

""")
