"""
Budget RAG Shared Package

Shared modules for Budget RAG system:
- database: PostgreSQL connection and chunk operations
- embedding: OpenAI embedding generation
"""

__version__ = "1.0.0"

from .database import (
    create_connection,
    insert_chunks_batch,
    search_chunks,
    DatabaseError,
    DatabaseConnectionError,
    DatabaseConfig
)

from .embedding import (
    generate_embeddings_for_chunks,
    generate_embedding,
    EmbeddingError,
    EmbeddingDimensionError,
    EmbeddingConfig
)

__all__ = [
    # Database exports
    'create_connection',
    'insert_chunks_batch',
    'search_chunks',
    'DatabaseError',
    'DatabaseConnectionError',
    'DatabaseConfig',
    # Embedding exports
    'generate_embeddings_for_chunks',
    'generate_embedding',
    'EmbeddingError',
    'EmbeddingDimensionError',
    'EmbeddingConfig',
]
