"""Database connection management with asyncpg pooling."""

import asyncpg
from pathlib import Path
from typing import Optional


class Database:
    """Database connection manager with connection pooling."""

    def __init__(self, database_url: str, min_pool_size: int = 5, max_pool_size: int = 20) -> None:
        """
        Initialize database connection manager.

        Args:
            database_url: PostgreSQL connection URL
            min_pool_size: Minimum number of connections in pool
            max_pool_size: Maximum number of connections in pool
        """
        self.database_url = database_url
        self.min_pool_size = min_pool_size
        self.max_pool_size = max_pool_size
        self._pool: Optional[asyncpg.Pool] = None

    async def connect(self) -> None:
        """Create connection pool."""
        if self._pool is None:
            self._pool = await asyncpg.create_pool(
                self.database_url,
                min_size=self.min_pool_size,
                max_size=self.max_pool_size,
                command_timeout=60,
            )

    async def close(self) -> None:
        """Close connection pool."""
        await self.disconnect()
        
    async def disconnect(self) -> None:
        """Close connection pool."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    async def __aenter__(self) -> "Database":
        """Async context manager entry."""
        await self.connect()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        """Async context manager exit."""
        await self.disconnect()

    def get_pool(self) -> asyncpg.Pool:
        """
        Get the connection pool.

        Returns:
            asyncpg.Pool instance

        Raises:
            RuntimeError: If pool is not initialized
        """
        if self._pool is None:
            raise RuntimeError("Database pool not initialized. Call connect() first.")
        return self._pool

    async def initialize_schema(self) -> None:
        """
        Initialize database schema from schema.sql file.

        Raises:
            RuntimeError: If pool is not initialized
            FileNotFoundError: If schema.sql is not found
        """
        pool = self.get_pool()

        # Read schema file
        schema_path = Path(__file__).parent / "schema.sql"
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema file not found: {schema_path}")

        schema_sql = schema_path.read_text()

        # Execute schema
        async with pool.acquire() as conn:
            await conn.execute(schema_sql)

    async def health_check(self) -> bool:
        """
        Check database connection health.

        Returns:
            True if database is accessible, False otherwise
        """
        try:
            pool = self.get_pool()
            async with pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception:
            return False
