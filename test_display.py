#!/usr/bin/env python3
"""Test script to verify message display."""

import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from dotenv import load_dotenv
from memory_hole.database.connection import Database
from memory_hole.database.queries import DatabaseQueries

load_dotenv()


async def test_messages():
    """Test retrieving messages from database."""
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("ERROR: DATABASE_URL not set")
        return

    print(f"Connecting to database...")
    db = Database(database_url)
    await db.connect()
    
    queries = DatabaseQueries(db.get_pool())
    
    print("Fetching recent messages...")
    messages = await queries.get_recent_messages(limit=50)
    
    print(f"\nFound {len(messages)} messages:\n")
    for msg in messages:
        print(f"[{msg.role}] {msg.content[:100]}...")
        print(f"  ID: {msg.id}, Created: {msg.created_at}")
        print()
    
    await db.close()


if __name__ == "__main__":
    asyncio.run(test_messages())
