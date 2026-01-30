"""
Embedding generation module for converting text to vector embeddings.

This module provides functionality to generate embeddings using OpenAI's
text-embedding-3-small model with batch processing and rate limit handling.
"""

import time
import logging
from typing import List, Dict, Any, Optional
from openai import OpenAI, RateLimitError, APIError
import os

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    """Custom exception for embedding generation errors."""
    pass


class EmbeddingDimensionError(Exception):
    """Custom exception for embedding dimension validation errors."""
    pass


class EmbeddingConfig:
    """Configuration for embedding generation."""

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        max_batch_size: int = 100,
        max_retries: int = 3,
        initial_retry_delay: float = 1.0,
        max_retry_delay: float = 60.0
    ):
        """
        Initialize embedding configuration.

        Args:
            model: OpenAI embedding model name
            dimensions: Expected embedding dimension
            max_batch_size: Maximum number of texts per batch
            max_retries: Maximum number of retry attempts
            initial_retry_delay: Initial delay in seconds for exponential backoff
            max_retry_delay: Maximum delay in seconds for retry
        """
        self.model = model
        self.dimensions = dimensions
        self.max_batch_size = max_batch_size
        self.max_retries = max_retries
        self.initial_retry_delay = initial_retry_delay
        self.max_retry_delay = max_retry_delay

        # Validate configuration
        if self.max_batch_size <= 0 or self.max_batch_size > 100:
            raise ValueError("max_batch_size must be between 1 and 100")
        if self.dimensions <= 0:
            raise ValueError("dimensions must be positive")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative")


def create_openai_client(api_key: Optional[str] = None) -> OpenAI:
    """
    Create an OpenAI client instance.

    Args:
        api_key: OpenAI API key (uses OPENAI_API_KEY env var if not provided)

    Returns:
        OpenAI client instance

    Raises:
        EmbeddingError: If API key is not provided or found in environment

    Example:
        >>> client = create_openai_client()
        >>> # Or with explicit API key
        >>> client = create_openai_client(api_key="sk-...")
    """
    if api_key is None:
        api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise EmbeddingError("OpenAI API key not found. Set OPENAI_API_KEY environment variable.")

    try:
        return OpenAI(api_key=api_key)
    except Exception as e:
        logger.error(f"Failed to create OpenAI client: {str(e)}")
        raise EmbeddingError(f"Failed to create OpenAI client: {str(e)}") from e


def validate_embedding_dimension(embedding: List[float], expected_dim: int = 1536) -> None:
    """
    Validate that an embedding has the expected dimension.

    Args:
        embedding: The embedding vector to validate
        expected_dim: Expected dimension (default: 1536 for text-embedding-3-small)

    Raises:
        EmbeddingDimensionError: If embedding dimension doesn't match expected

    Example:
        >>> embedding = [0.1] * 1536
        >>> validate_embedding_dimension(embedding)  # No error
        >>> bad_embedding = [0.1] * 512
        >>> validate_embedding_dimension(bad_embedding)  # Raises error
    """
    if len(embedding) != expected_dim:
        raise EmbeddingDimensionError(
            f"Invalid embedding dimension: expected {expected_dim}, got {len(embedding)}"
        )


def generate_embedding(
    text: str,
    client: Optional[OpenAI] = None,
    config: Optional[EmbeddingConfig] = None
) -> List[float]:
    """
    Generate embedding for a single text.

    Args:
        text: Text to generate embedding for
        client: OpenAI client (creates new one if not provided)
        config: Embedding configuration (uses defaults if not provided)

    Returns:
        List of floats representing the embedding vector

    Raises:
        EmbeddingError: If embedding generation fails
        EmbeddingDimensionError: If embedding dimension is invalid

    Example:
        >>> text = "The FY 2024 budget proposes $6.9 trillion"
        >>> embedding = generate_embedding(text)
        >>> len(embedding)
        1536
    """
    if not text or not text.strip():
        raise EmbeddingError("Text cannot be empty")

    if client is None:
        client = create_openai_client()

    if config is None:
        config = EmbeddingConfig()

    try:
        response = client.embeddings.create(
            input=text,
            model=config.model
        )

        embedding = response.data[0].embedding

        # Validate dimension
        validate_embedding_dimension(embedding, config.dimensions)

        return embedding

    except EmbeddingDimensionError:
        raise
    except Exception as e:
        logger.error(f"Failed to generate embedding: {str(e)}")
        raise EmbeddingError(f"Failed to generate embedding: {str(e)}") from e


def generate_embeddings_batch(
    texts: List[str],
    client: Optional[OpenAI] = None,
    config: Optional[EmbeddingConfig] = None
) -> List[List[float]]:
    """
    Generate embeddings for multiple texts with batch processing and retry logic.

    Automatically splits large batches and handles rate limiting with exponential backoff.

    Args:
        texts: List of texts to generate embeddings for
        client: OpenAI client (creates new one if not provided)
        config: Embedding configuration (uses defaults if not provided)

    Returns:
        List of embedding vectors in the same order as input texts

    Raises:
        EmbeddingError: If embedding generation fails after retries
        EmbeddingDimensionError: If any embedding dimension is invalid

    Example:
        >>> texts = ["Budget 2024", "Defense spending", "Healthcare costs"]
        >>> embeddings = generate_embeddings_batch(texts)
        >>> len(embeddings)
        3
        >>> len(embeddings[0])
        1536
    """
    if not texts:
        return []

    # Filter out empty texts but keep track of indices
    valid_texts = [(i, text) for i, text in enumerate(texts) if text and text.strip()]

    if not valid_texts:
        raise EmbeddingError("All texts are empty")

    if client is None:
        client = create_openai_client()

    if config is None:
        config = EmbeddingConfig()

    # Split into batches if necessary
    all_embeddings = []
    indices = []

    for i in range(0, len(valid_texts), config.max_batch_size):
        batch = valid_texts[i:i + config.max_batch_size]
        batch_texts = [text for _, text in batch]
        batch_indices = [idx for idx, _ in batch]

        # Generate embeddings for this batch with retry logic
        batch_embeddings = _generate_batch_with_retry(
            batch_texts,
            client,
            config
        )

        all_embeddings.extend(batch_embeddings)
        indices.extend(batch_indices)

    # Reorder embeddings to match original input order
    result = [None] * len(texts)
    for idx, embedding in zip(indices, all_embeddings):
        result[idx] = embedding

    # Fill in None for empty texts with zero vectors
    for i, text in enumerate(texts):
        if result[i] is None:
            result[i] = [0.0] * config.dimensions

    return result


def _generate_batch_with_retry(
    texts: List[str],
    client: OpenAI,
    config: EmbeddingConfig
) -> List[List[float]]:
    """
    Generate embeddings for a batch with exponential backoff retry logic.

    Args:
        texts: List of texts to embed (must be <= max_batch_size)
        client: OpenAI client
        config: Embedding configuration

    Returns:
        List of embedding vectors

    Raises:
        EmbeddingError: If generation fails after all retries
    """
    retry_delay = config.initial_retry_delay
    last_error = None

    for attempt in range(config.max_retries + 1):
        try:
            response = client.embeddings.create(
                input=texts,
                model=config.model
            )

            # Extract embeddings in order
            embeddings = [item.embedding for item in sorted(response.data, key=lambda x: x.index)]

            # Validate all dimensions
            for embedding in embeddings:
                validate_embedding_dimension(embedding, config.dimensions)

            return embeddings

        except RateLimitError as e:
            last_error = e
            if attempt < config.max_retries:
                logger.warning(
                    f"Rate limit hit, retrying in {retry_delay}s "
                    f"(attempt {attempt + 1}/{config.max_retries})"
                )
                time.sleep(retry_delay)
                # Exponential backoff with cap
                retry_delay = min(retry_delay * 2, config.max_retry_delay)
            else:
                logger.error(f"Rate limit exceeded after {config.max_retries} retries")
                raise EmbeddingError(
                    f"Rate limit exceeded after {config.max_retries} retries"
                ) from e

        except EmbeddingDimensionError:
            raise

        except APIError as e:
            last_error = e
            if attempt < config.max_retries:
                logger.warning(
                    f"API error, retrying in {retry_delay}s "
                    f"(attempt {attempt + 1}/{config.max_retries}): {str(e)}"
                )
                time.sleep(retry_delay)
                retry_delay = min(retry_delay * 2, config.max_retry_delay)
            else:
                logger.error(f"API error after {config.max_retries} retries: {str(e)}")
                raise EmbeddingError(
                    f"API error after {config.max_retries} retries: {str(e)}"
                ) from e

        except Exception as e:
            logger.error(f"Unexpected error generating embeddings: {str(e)}")
            raise EmbeddingError(f"Failed to generate embeddings: {str(e)}") from e

    # Should not reach here, but just in case
    raise EmbeddingError(f"Failed to generate embeddings after retries") from last_error


def generate_embeddings_for_chunks(
    chunks: List[Dict[str, Any]],
    text_field: str = "text",
    client: Optional[OpenAI] = None,
    config: Optional[EmbeddingConfig] = None
) -> List[Dict[str, Any]]:
    """
    Generate embeddings for a list of chunk dictionaries.

    Args:
        chunks: List of chunk dictionaries (must have text_field key)
        text_field: Name of the field containing text (default: "text")
        client: OpenAI client (creates new one if not provided)
        config: Embedding configuration (uses defaults if not provided)

    Returns:
        List of chunks with "embedding" field added

    Example:
        >>> chunks = [
        ...     {"text": "Budget 2024", "page": 1},
        ...     {"text": "Defense spending", "page": 2}
        ... ]
        >>> chunks_with_embeddings = generate_embeddings_for_chunks(chunks)
        >>> "embedding" in chunks_with_embeddings[0]
        True
    """
    if not chunks:
        return []

    # Extract texts
    texts = [chunk.get(text_field, "") for chunk in chunks]

    # Generate embeddings
    embeddings = generate_embeddings_batch(texts, client, config)

    # Add embeddings to chunks
    result = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_with_embedding = chunk.copy()
        chunk_with_embedding["embedding"] = embedding
        result.append(chunk_with_embedding)

    return result
