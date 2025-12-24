#!/usr/bin/env python3
"""Run migration to add 'paste' source type."""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from memory_hole.database.connection import Database


async def run_migration():
    """Run the migration to add 'paste' source type."""
    load_dotenv()
    
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        print("Error: DATABASE_URL not set", file=sys.stderr)
        sys.exit(1)
    
    print("Running migration: Add 'paste' to source_type constraint")
    print("=" * 60)
    
    db = Database(database_url)
    await db.connect()
    
    try:
        async with db.get_pool().acquire() as conn:
            # Drop the old constraint
            print("\n1. Dropping old constraint...")
            await conn.execute(
                "ALTER TABLE rag_documents DROP CONSTRAINT IF EXISTS rag_documents_source_type_check"
            )
            print("   ✓ Old constraint dropped")
            
            # Add the new constraint
            print("\n2. Adding new constraint with 'paste'...")
            await conn.execute(
                "ALTER TABLE rag_documents ADD CONSTRAINT rag_documents_source_type_check "
                "CHECK (source_type IN ('file', 'url', 'paste'))"
            )
            print("   ✓ New constraint added")
            
        print("\n" + "=" * 60)
        print("✓ Migration complete!")
        print("\nThe 'paste' source type is now allowed in rag_documents table.")
        
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(run_migration())
