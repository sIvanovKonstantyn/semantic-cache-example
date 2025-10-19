import logging
from contextlib import contextmanager
from typing import List, Tuple, Optional

import psycopg2
from psycopg2.extras import RealDictCursor

from ..config.settings import DatabaseConfig
from ..core.exceptions import DatabaseError

logger = logging.getLogger(__name__)


class VectorDatabase:
    def __init__(self, config: DatabaseConfig):
        self.config = config
        self._conn: Optional[psycopg2.connection] = None
        self._setup_database()

    def _setup_database(self) -> None:
        """Initialize database connection and create tables."""
        try:
            self._conn = psycopg2.connect(self.config.url)
            self._conn.autocommit = True
            self._create_tables()
            logger.info("Database initialized successfully")
        except psycopg2.Error as e:
            raise DatabaseError(f"Failed to initialize database: {e}")

    def _create_tables(self) -> None:
        """Create necessary tables and indexes."""
        with self._get_cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    embedding vector(384),
                    source TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    id SERIAL PRIMARY KEY,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    embedding vector(384),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS documents_embedding_idx 
                ON documents USING ivfflat (embedding vector_cosine_ops);
            """)
            cur.execute("""
                CREATE INDEX IF NOT EXISTS cache_embedding_idx 
                ON cache USING ivfflat (embedding vector_cosine_ops);
            """)

    @contextmanager
    def _get_cursor(self):
        """Context manager for database cursor."""
        if not self._conn:
            raise DatabaseError("Database connection not established")
        
        cursor = self._conn.cursor(cursor_factory=RealDictCursor)
        try:
            yield cursor
        except psycopg2.Error as e:
            self._conn.rollback()
            raise DatabaseError(f"Database operation failed: {e}")
        finally:
            cursor.close()

    def store_document(self, content: str, embedding: List[float], source: str = None) -> None:
        """Store document with its embedding."""
        try:
            with self._get_cursor() as cur:
                cur.execute("""
                    INSERT INTO documents (content, embedding, source)
                    VALUES (%s, %s, %s)
                """, (content, embedding, source))
            logger.debug(f"Stored document from source: {source}")
        except Exception as e:
            raise DatabaseError(f"Failed to store document: {e}")

    def search_similar(self, query_embedding: List[float], limit: int = 3) -> List[Tuple[str, float]]:
        """Search for similar documents using vector similarity."""
        try:
            with self._get_cursor() as cur:
                cur.execute("""
                    SELECT content, 1 - (embedding <=> %s::vector) as similarity
                    FROM documents
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """, (query_embedding, query_embedding, limit))
                results = cur.fetchall()
                return [(row['content'], row['similarity']) for row in results]
        except Exception as e:
            raise DatabaseError(f"Failed to search documents: {e}")

    def store_cache(self, query: str, answer: str, embedding: List[float]) -> None:
        """Store cached query-answer pair with embedding."""
        try:
            with self._get_cursor() as cur:
                cur.execute("""
                    INSERT INTO cache (query, answer, embedding)
                    VALUES (%s, %s, %s)
                """, (query, answer, embedding))
            logger.debug(f"Stored cache for query: {query[:50]}...")
        except Exception as e:
            raise DatabaseError(f"Failed to store cache: {e}")

    def search_cache(self, query_embedding: List[float], threshold: float = 0.8) -> Optional[str]:
        """Search for cached answer using similarity threshold."""
        try:
            with self._get_cursor() as cur:
                cur.execute("""
                    SELECT answer, 1 - (embedding <=> %s::vector) as similarity
                    FROM cache
                    WHERE 1 - (embedding <=> %s::vector) >= %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT 1
                """, (query_embedding, query_embedding, threshold, query_embedding))
                result = cur.fetchone()
                return result['answer'] if result else None
        except Exception as e:
            raise DatabaseError(f"Failed to search cache: {e}")

    def close(self) -> None:
        """Close database connection."""
        if self._conn:
            self._conn.close()
            self._conn = None
            logger.info("Database connection closed")