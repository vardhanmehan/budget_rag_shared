"""
Database operations module for PostgreSQL with pgvector support.

This module provides functionality for managing database connections,
inserting chunks with embeddings, and performing vector similarity searches.
"""

import logging
import os
from typing import List, Dict, Any, Optional
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class DatabaseError(Exception):
    """Custom exception for database operation errors."""
    pass


class DatabaseConnectionError(DatabaseError):
    """Custom exception for database connection errors."""
    pass


class DatabaseConfig:
    """Configuration for database connection."""

    def __init__(
        self,
        host: str = None,
        port: int = None,
        database: str = None,
        user: str = None,
        password: str = None,
        min_conn: int = 1,
        max_conn: int = 10
    ):
        """
        Initialize database configuration.

        Args:
            host: Database host (uses DB_HOST env var if not provided)
            port: Database port (uses DB_PORT env var if not provided)
            database: Database name (uses DB_NAME env var if not provided)
            user: Database user (uses DB_USER env var if not provided)
            password: Database password (uses DB_PASSWORD env var if not provided)
            min_conn: Minimum connections in pool
            max_conn: Maximum connections in pool
        """
        self.host = host or os.getenv("DB_HOST", "localhost")
        self.port = port or int(os.getenv("DB_PORT", "5432"))
        self.database = database or os.getenv("DB_NAME", "budget_chatbot")
        self.user = user or os.getenv("DB_USER", "postgres")
        self.password = password or os.getenv("DB_PASSWORD", "")
        self.min_conn = min_conn
        self.max_conn = max_conn

        # Validate configuration
        if not self.database or self.database.strip() == "":
            raise ValueError("Database name is required")
        if self.min_conn < 1:
            raise ValueError("min_conn must be at least 1")
        if self.max_conn < self.min_conn:
            raise ValueError("max_conn must be >= min_conn")


def create_connection(config: Optional[DatabaseConfig] = None):
    """
    Create a database connection.

    Args:
        config: Database configuration (uses defaults if not provided)

    Returns:
        Database connection object

    Raises:
        DatabaseConnectionError: If connection fails

    Example:
        >>> config = DatabaseConfig(database="test_db")
        >>> conn = create_connection(config)
        >>> conn.close()
    """
    try:
        import psycopg2
    except ImportError:
        raise DatabaseConnectionError(
            "psycopg2 not installed. Install with: pip install psycopg2-binary"
        )

    if config is None:
        config = DatabaseConfig()

    try:
        conn = psycopg2.connect(
            host=config.host,
            port=config.port,
            database=config.database,
            user=config.user,
            password=config.password
        )
        return conn
    except Exception as e:
        logger.error(f"Failed to connect to database: {str(e)}")
        raise DatabaseConnectionError(f"Failed to connect to database: {str(e)}") from e


@contextmanager
def get_connection(config: Optional[DatabaseConfig] = None):
    """
    Context manager for database connections with automatic cleanup.

    Args:
        config: Database configuration

    Yields:
        Database connection

    Example:
        >>> with get_connection() as conn:
        ...     cursor = conn.cursor()
        ...     cursor.execute("SELECT 1")
    """
    conn = None
    try:
        conn = create_connection(config)
        yield conn
    finally:
        if conn:
            conn.close()


def initialize_schema(conn) -> None:
    """
    Initialize database schema with pgvector extension and tables.

    Args:
        conn: Database connection

    Raises:
        DatabaseError: If schema initialization fails

    Example:
        >>> conn = create_connection()
        >>> initialize_schema(conn)
        >>> conn.close()
    """
    try:
        cursor = conn.cursor()

        # Create pgvector extension
        cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")

        # Create chunks table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS chunks (
                id SERIAL PRIMARY KEY,
                text TEXT NOT NULL,
                embedding vector(1536) NOT NULL,
                pdf_name VARCHAR(255) NOT NULL,
                s3_bucket VARCHAR(255),
                s3_key TEXT,
                pages INTEGER[] NOT NULL,
                start_char INTEGER,
                end_char INTEGER,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Create index for vector similarity search
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS chunks_embedding_idx
            ON chunks USING ivfflat (embedding vector_cosine_ops)
        """)

        # Create index for PDF name filtering
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS chunks_pdf_name_idx
            ON chunks (pdf_name)
        """)

        conn.commit()
        cursor.close()
        logger.info("Database schema initialized successfully")

    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to initialize schema: {str(e)}")
        raise DatabaseError(f"Failed to initialize schema: {str(e)}") from e


def insert_chunk(
    conn,
    text: str,
    embedding: List[float],
    pdf_name: str,
    pages: List[int],
    s3_bucket: Optional[str] = None,
    s3_key: Optional[str] = None,
    start_char: Optional[int] = None,
    end_char: Optional[int] = None
) -> int:
    """
    Insert a single chunk with its embedding into the database.

    Args:
        conn: Database connection
        text: Chunk text content
        embedding: Embedding vector (must be 1536 dimensions)
        pdf_name: Name of the PDF file
        pages: List of page numbers the chunk spans
        s3_bucket: S3 bucket name (optional)
        s3_key: S3 object key (optional)
        start_char: Starting character position (optional)
        end_char: Ending character position (optional)

    Returns:
        ID of the inserted chunk

    Raises:
        DatabaseError: If insertion fails

    Example:
        >>> embedding = [0.1] * 1536
        >>> chunk_id = insert_chunk(
        ...     conn, "Budget text", embedding, "budget.pdf", [1, 2]
        ... )
    """
    if len(embedding) != 1536:
        raise DatabaseError(f"Invalid embedding dimension: expected 1536, got {len(embedding)}")

    if not pages:
        raise DatabaseError("Pages list cannot be empty")

    try:
        cursor = conn.cursor()

        cursor.execute("""
            INSERT INTO chunks (
                text, embedding, pdf_name, pages,
                s3_bucket, s3_key, start_char, end_char
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
        """, (
            text,
            str(embedding),  # pgvector accepts string representation
            pdf_name,
            pages,
            s3_bucket,
            s3_key,
            start_char,
            end_char
        ))

        chunk_id = cursor.fetchone()[0]
        conn.commit()
        cursor.close()

        return chunk_id

    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to insert chunk: {str(e)}")
        raise DatabaseError(f"Failed to insert chunk: {str(e)}") from e


def insert_chunks_batch(
    conn,
    chunks: List[Dict[str, Any]],
    batch_size: int = 100
) -> List[int]:
    """
    Insert multiple chunks in batches for better performance.

    Args:
        conn: Database connection
        chunks: List of chunk dictionaries with keys:
            - text: Chunk text
            - embedding: Embedding vector
            - pdf_name: PDF file name
            - pages: List of page numbers
            - s3_bucket: (optional) S3 bucket
            - s3_key: (optional) S3 key
            - start_char: (optional) Start position
            - end_char: (optional) End position
        batch_size: Number of chunks per batch (default: 100)

    Returns:
        List of inserted chunk IDs

    Raises:
        DatabaseError: If batch insertion fails

    Example:
        >>> chunks = [
        ...     {
        ...         "text": "Budget text",
        ...         "embedding": [0.1] * 1536,
        ...         "pdf_name": "budget.pdf",
        ...         "pages": [1]
        ...     }
        ... ]
        >>> chunk_ids = insert_chunks_batch(conn, chunks)
    """
    if not chunks:
        return []

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    chunk_ids = []

    try:
        # Process in batches
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i:i + batch_size]

            cursor = conn.cursor()

            # Prepare batch insert
            values = []
            for chunk in batch:
                # Validate required fields
                if "text" not in chunk or "embedding" not in chunk:
                    raise DatabaseError("Chunk missing required fields: text, embedding")
                if "pdf_name" not in chunk or "pages" not in chunk:
                    raise DatabaseError("Chunk missing required fields: pdf_name, pages")

                # Validate embedding dimension
                if len(chunk["embedding"]) != 1536:
                    raise DatabaseError(
                        f"Invalid embedding dimension: expected 1536, got {len(chunk['embedding'])}"
                    )

                values.append((
                    chunk["text"],
                    str(chunk["embedding"]),
                    chunk["pdf_name"],
                    chunk["pages"],
                    chunk.get("s3_bucket"),
                    chunk.get("s3_key"),
                    chunk.get("start_char"),
                    chunk.get("end_char")
                ))

            # Build batch INSERT with VALUES for all rows
            # executemany() doesn't support RETURNING, so we use a single INSERT with multiple VALUES
            placeholders = []
            flat_values = []
            for val_tuple in values:
                placeholders.append(
                    f"(%s, %s, %s, %s, %s, %s, %s, %s)"
                )
                flat_values.extend(val_tuple)

            # Execute single INSERT with all values
            query = f"""
                INSERT INTO chunks (
                    text, embedding, pdf_name, pages,
                    s3_bucket, s3_key, start_char, end_char
                )
                VALUES {', '.join(placeholders)}
                RETURNING id
            """
            cursor.execute(query, flat_values)

            # Fetch all IDs from this batch
            batch_ids = [row[0] for row in cursor.fetchall()]
            chunk_ids.extend(batch_ids)

            conn.commit()
            cursor.close()

        logger.info(f"Successfully inserted {len(chunk_ids)} chunks")
        return chunk_ids

    except DatabaseError:
        conn.rollback()
        raise
    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to insert chunks batch: {str(e)}")
        raise DatabaseError(f"Failed to insert chunks batch: {str(e)}") from e


def vector_similarity_search(
    conn,
    query_embedding: List[float],
    top_k: int = 5,
    pdf_name: Optional[str] = None,
    similarity_threshold: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Perform vector similarity search using cosine distance.

    Args:
        conn: Database connection
        query_embedding: Query embedding vector (1536 dimensions)
        top_k: Number of results to return (default: 5)
        pdf_name: Filter by PDF name (optional)
        similarity_threshold: Minimum similarity score (0-1, default: 0)

    Returns:
        List of dictionaries containing:
            - id: Chunk ID
            - text: Chunk text
            - pdf_name: PDF file name
            - pages: List of page numbers
            - similarity: Similarity score (0-1, higher is more similar)
            - s3_bucket: S3 bucket (if available)
            - s3_key: S3 key (if available)

    Raises:
        DatabaseError: If search fails

    Example:
        >>> query_emb = [0.1] * 1536
        >>> results = vector_similarity_search(conn, query_emb, top_k=5)
        >>> for result in results:
        ...     print(f"Similarity: {result['similarity']}, Text: {result['text']}")
    """
    if len(query_embedding) != 1536:
        raise DatabaseError(
            f"Invalid embedding dimension: expected 1536, got {len(query_embedding)}"
        )

    if top_k <= 0:
        raise ValueError("top_k must be positive")

    if similarity_threshold < 0 or similarity_threshold > 1:
        raise ValueError("similarity_threshold must be between 0 and 1")

    try:
        cursor = conn.cursor()

        # Build query with optional PDF name filter
        query = """
            SELECT
                id, text, pdf_name, pages, s3_bucket, s3_key,
                1 - (embedding <=> %s::vector) as similarity
            FROM chunks
        """

        params = [str(query_embedding)]

        if pdf_name:
            query += " WHERE pdf_name = %s"
            params.append(pdf_name)

        # Add similarity threshold filter
        if pdf_name:
            query += " AND 1 - (embedding <=> %s::vector) >= %s"
            params.extend([str(query_embedding), similarity_threshold])
        else:
            query += " WHERE 1 - (embedding <=> %s::vector) >= %s"
            params.extend([str(query_embedding), similarity_threshold])

        query += " ORDER BY embedding <=> %s::vector LIMIT %s"
        params.extend([str(query_embedding), top_k])

        cursor.execute(query, params)

        results = []
        for row in cursor.fetchall():
            results.append({
                "id": row[0],
                "text": row[1],
                "pdf_name": row[2],
                "pages": row[3],
                "s3_bucket": row[4],
                "s3_key": row[5],
                "similarity": float(row[6])
            })

        cursor.close()
        return results

    except Exception as e:
        logger.error(f"Failed to perform similarity search: {str(e)}")
        raise DatabaseError(f"Failed to perform similarity search: {str(e)}") from e


def delete_chunks_by_pdf(conn, pdf_name: str) -> int:
    """
    Delete all chunks for a specific PDF.

    Args:
        conn: Database connection
        pdf_name: Name of the PDF file

    Returns:
        Number of chunks deleted

    Raises:
        DatabaseError: If deletion fails

    Example:
        >>> deleted_count = delete_chunks_by_pdf(conn, "budget_2024.pdf")
        >>> print(f"Deleted {deleted_count} chunks")
    """
    try:
        cursor = conn.cursor()

        cursor.execute("""
            DELETE FROM chunks
            WHERE pdf_name = %s
        """, (pdf_name,))

        deleted_count = cursor.rowcount
        conn.commit()
        cursor.close()

        logger.info(f"Deleted {deleted_count} chunks for PDF: {pdf_name}")
        return deleted_count

    except Exception as e:
        conn.rollback()
        logger.error(f"Failed to delete chunks: {str(e)}")
        raise DatabaseError(f"Failed to delete chunks: {str(e)}") from e


def get_chunk_by_id(conn, chunk_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve a specific chunk by its ID.

    Args:
        conn: Database connection
        chunk_id: Chunk ID

    Returns:
        Chunk dictionary or None if not found

    Example:
        >>> chunk = get_chunk_by_id(conn, 123)
        >>> if chunk:
        ...     print(chunk["text"])
    """
    try:
        cursor = conn.cursor()

        cursor.execute("""
            SELECT id, text, pdf_name, pages, s3_bucket, s3_key, start_char, end_char
            FROM chunks
            WHERE id = %s
        """, (chunk_id,))

        row = cursor.fetchone()
        cursor.close()

        if row:
            return {
                "id": row[0],
                "text": row[1],
                "pdf_name": row[2],
                "pages": row[3],
                "s3_bucket": row[4],
                "s3_key": row[5],
                "start_char": row[6],
                "end_char": row[7]
            }

        return None

    except Exception as e:
        logger.error(f"Failed to get chunk by id: {str(e)}")
        raise DatabaseError(f"Failed to get chunk by id: {str(e)}") from e
