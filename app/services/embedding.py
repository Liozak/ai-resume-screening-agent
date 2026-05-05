"""
Embedding Service.

Handles:
- Generating embeddings via Gemini API (gemini-embedding-2)
- Chunking large documents before embedding
- Building and querying FAISS indices for similarity search
"""

import logging
import numpy as np
import faiss
from google import genai

from app.config import (
    GEMINI_API_KEY,
    EMBEDDING_MODEL,
    EMBEDDING_DIM,
    MAX_CHUNK_CHARS,
)
from app.services.cache import embedding_cache
from app.utils.helpers import compute_text_hash, retry_with_backoff

logger = logging.getLogger(__name__)

# Initialize Gemini client
_client: genai.Client | None = None


def get_client() -> genai.Client:
    """Get or create the Gemini API client."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is not set. Please set it in your .env file."
            )
        _client = genai.Client(api_key=GEMINI_API_KEY)
        logger.info("Gemini client initialized")
    return _client


def chunk_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """
    Split text into chunks that fit within the embedding model's limits.

    Splits on paragraph boundaries first, then on sentence boundaries
    if paragraphs are too long.

    Args:
        text: Full document text.
        max_chars: Maximum characters per chunk.

    Returns:
        List of text chunks.
    """
    if len(text) <= max_chars:
        return [text]

    chunks = []
    paragraphs = text.split("\n\n")
    current_chunk = ""

    for paragraph in paragraphs:
        # If a single paragraph exceeds max_chars, split it further
        if len(paragraph) > max_chars:
            # Save current chunk if non-empty
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
                current_chunk = ""

            # Split long paragraph by sentences
            sentences = paragraph.replace(". ", ".\n").split("\n")
            for sentence in sentences:
                if len(current_chunk) + len(sentence) + 1 <= max_chars:
                    current_chunk += sentence + " "
                else:
                    if current_chunk.strip():
                        chunks.append(current_chunk.strip())
                    current_chunk = sentence + " "
        elif len(current_chunk) + len(paragraph) + 2 <= max_chars:
            current_chunk += paragraph + "\n\n"
        else:
            if current_chunk.strip():
                chunks.append(current_chunk.strip())
            current_chunk = paragraph + "\n\n"

    # Don't forget the last chunk
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    logger.debug(f"Split text ({len(text)} chars) into {len(chunks)} chunks")
    return chunks


@retry_with_backoff(max_retries=3, backoff_base=2.0)
def _call_embed_api(text: str) -> list[float]:
    """
    Call the Gemini embedding API for a single text.

    Decorated with retry logic for transient API failures.

    Args:
        text: Text to embed.

    Returns:
        List of float values representing the embedding.
    """
    client = get_client()
    result = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=text,
        config={"output_dimensionality": EMBEDDING_DIM},
    )
    return result.embeddings[0].values


def get_embedding(text: str) -> np.ndarray:
    """
    Get the embedding for a text string.

    For short texts, embeds directly. For long texts, chunks the text,
    embeds each chunk, and averages the embeddings.

    Results are cached by text hash.

    Args:
        text: Text to embed.

    Returns:
        Embedding as a numpy array of shape (EMBEDDING_DIM,).
    """
    # Check cache first
    text_hash = compute_text_hash(text)
    cached = embedding_cache.get(text_hash)
    if cached is not None:
        return cached

    # Chunk if necessary
    chunks = chunk_text(text)

    if len(chunks) == 1:
        # Single chunk — embed directly
        values = _call_embed_api(chunks[0])
        embedding = np.array(values, dtype=np.float32)
    else:
        # Multiple chunks — embed each and average
        logger.info(f"Embedding {len(chunks)} chunks for document")
        chunk_embeddings = []
        for i, chunk in enumerate(chunks):
            values = _call_embed_api(chunk)
            chunk_embeddings.append(np.array(values, dtype=np.float32))
            logger.debug(f"  Embedded chunk {i + 1}/{len(chunks)}")

        # Average all chunk embeddings
        embedding = np.mean(chunk_embeddings, axis=0).astype(np.float32)

    # L2 normalize for cosine similarity via inner product
    norm = np.linalg.norm(embedding)
    if norm > 0:
        embedding = embedding / norm

    # Cache the result
    embedding_cache.set(text_hash, embedding)

    return embedding


def build_faiss_index(embeddings: list[np.ndarray]) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index from a list of embeddings.

    Since embeddings are L2-normalized, inner product = cosine similarity.

    Args:
        embeddings: List of numpy arrays, each of shape (EMBEDDING_DIM,).

    Returns:
        FAISS IndexFlatIP index.
    """
    if not embeddings:
        raise ValueError("Cannot build FAISS index with no embeddings")

    dim = embeddings[0].shape[0]
    index = faiss.IndexFlatIP(dim)

    # Stack embeddings into a matrix
    matrix = np.vstack(embeddings).astype(np.float32)
    index.add(matrix)

    logger.info(f"Built FAISS index with {index.ntotal} vectors (dim={dim})")
    return index


def search_similar(
    index: faiss.IndexFlatIP,
    query_embedding: np.ndarray,
    k: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Search the FAISS index for the top-k most similar vectors.

    Args:
        index: FAISS index to search.
        query_embedding: Query vector of shape (EMBEDDING_DIM,).
        k: Number of results to return.

    Returns:
        Tuple of (distances, indices), each of shape (1, k).
        Distances are cosine similarities (higher = more similar).
    """
    # Ensure query is 2D
    query = query_embedding.reshape(1, -1).astype(np.float32)

    # Cap k at the number of vectors in the index
    k = min(k, index.ntotal)

    distances, indices = index.search(query, k)

    logger.info(
        f"FAISS search: top-{k} similarities = "
        f"{[f'{d:.4f}' for d in distances[0]]}"
    )
    return distances, indices
