"""
Configuration module for Budget RAG shared package.

Centralizes environment variable management and common settings.
"""

import os
from typing import Optional


class Config:
    """Shared configuration for Budget RAG services."""

    # Database Configuration
    DB_HOST: str = os.getenv('DB_HOST', 'localhost')
    DB_PORT: int = int(os.getenv('DB_PORT', '5432'))
    DB_NAME: str = os.getenv('DB_NAME', 'rag_db')
    DB_USER: str = os.getenv('DB_USER', 'postgres')
    DB_PASSWORD: str = os.getenv('DB_PASSWORD', '')
    
    # OpenAI Configuration
    OPENAI_API_KEY: str = os.getenv('OPENAI_API_KEY', '')
    OPENAI_EMBEDDING_MODEL: str = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
    EMBEDDING_DIMENSIONS: int = int(os.getenv('EMBEDDING_DIMENSIONS', '1536'))
    
    # Connection Pool Settings
    DB_MIN_CONNECTIONS: int = int(os.getenv('DB_MIN_CONNECTIONS', '1'))
    DB_MAX_CONNECTIONS: int = int(os.getenv('DB_MAX_CONNECTIONS', '10'))
    
    # Chunking Settings (for ingestion service)
    CHUNK_SIZE: int = int(os.getenv('CHUNK_SIZE', '512'))
    CHUNK_OVERLAP: int = int(os.getenv('CHUNK_OVERLAP', '100'))
    
    # Retrieval Settings (for agent service)
    DEFAULT_TOP_K: int = int(os.getenv('DEFAULT_TOP_K', '5'))
    DEFAULT_SIMILARITY_THRESHOLD: float = float(os.getenv('DEFAULT_SIMILARITY_THRESHOLD', '0.5'))
    
    @classmethod
    def validate(cls) -> None:
        """Validate that required environment variables are set."""
        missing = []
        
        if not cls.OPENAI_API_KEY:
            missing.append('OPENAI_API_KEY')
        if not cls.DB_PASSWORD:
            missing.append('DB_PASSWORD')
            
        if missing:
            raise ValueError(f"Missing required environment variables: {', '.join(missing)}")
    
    @classmethod
    def get_database_url(cls) -> str:
        """Get PostgreSQL connection URL."""
        return f"postgresql://{cls.DB_USER}:{cls.DB_PASSWORD}@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"


# Validate configuration on import (optional, comment out if not desired)
# Config.validate()
