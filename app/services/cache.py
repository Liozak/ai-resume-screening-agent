"""
Embedding Cache Service.

Provides an in-memory cache for embeddings keyed by text hash,
to avoid recomputing embeddings for unchanged resume content.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingCache:
    """
    In-memory cache for document embeddings.

    Keys are SHA-256 hashes of the document text.
    Values are numpy arrays of the embedding vectors.
    """

    def __init__(self):
        self._cache: dict[str, np.ndarray] = {}
        self._hits: int = 0
        self._misses: int = 0

    def get(self, text_hash: str) -> np.ndarray | None:
        """
        Retrieve a cached embedding by text hash.

        Args:
            text_hash: SHA-256 hash of the document text.

        Returns:
            Cached embedding as numpy array, or None if not found.
        """
        embedding = self._cache.get(text_hash)
        if embedding is not None:
            self._hits += 1
            logger.debug(f"Cache HIT for hash {text_hash[:12]}...")
        else:
            self._misses += 1
            logger.debug(f"Cache MISS for hash {text_hash[:12]}...")
        return embedding

    def set(self, text_hash: str, embedding: np.ndarray) -> None:
        """
        Store an embedding in the cache.

        Args:
            text_hash: SHA-256 hash of the document text.
            embedding: Embedding vector as numpy array.
        """
        self._cache[text_hash] = embedding.copy()
        logger.debug(f"Cached embedding for hash {text_hash[:12]}...")

    def clear(self) -> None:
        """Clear all cached embeddings."""
        count = len(self._cache)
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        logger.info(f"Cleared {count} cached embeddings")

    @property
    def size(self) -> int:
        """Number of cached embeddings."""
        return len(self._cache)

    @property
    def stats(self) -> dict:
        """Cache hit/miss statistics."""
        total = self._hits + self._misses
        hit_rate = (self._hits / total * 100) if total > 0 else 0
        return {
            "size": self.size,
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": f"{hit_rate:.1f}%",
        }


# Global cache instance
embedding_cache = EmbeddingCache()
