#!/usr/bin/env python3
"""Initialize the Memory Hole database schema."""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from memory_hole.database.connection import Database

async def main() -> None:
    """Initialize database schema."""
    # Load environment variables
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Error: DATABASE_URL not found in environment variables.", file=sys.stderr)
        print("Please create a .env file with your database connection details.", file=sys.stderr)
        sys.exit(1)
    
    print(f"Connecting to database...")
    
    try:
        db = Database(database_url)
        async with db:
            # Check connection
            if not await db.health_check():
                print("Error: Unable to connect to database.", file=sys.stderr)
                sys.exit(1)
            
            print("Connection successful!")
            print("Initializing schema...")
            
            # Initialize schema
            await db.initialize_schema()
            
            print("✓ Database schema initialized successfully!")
            print("\nThe following tables have been created:")
            print("  - chat_messages")
            print("  - chat_summaries")
            print("  - rag_documents")
            
    except FileNotFoundError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error initializing database: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
