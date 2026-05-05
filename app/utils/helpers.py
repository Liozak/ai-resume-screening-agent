"""
Utility helpers for the AI Resume Screening Agent.

Provides:
- Retry with exponential backoff
- JSON extraction from LLM output
- Text hashing for cache keys
- Score normalization
"""

import re
import json
import time
import hashlib
import logging
import functools
from typing import Any, Callable

logger = logging.getLogger(__name__)


def retry_with_backoff(
    max_retries: int = 3,
    backoff_base: float = 2.0,
    exceptions: tuple = (Exception,),
):
    """
    Decorator that retries a function with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts.
        backoff_base: Base for exponential backoff (seconds).
        exceptions: Tuple of exception types to catch.

    Usage:
        @retry_with_backoff(max_retries=3)
        def my_api_call():
            ...
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args, **kwargs) -> Any:
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        wait_time = backoff_base ** attempt
                        logger.warning(
                            f"Attempt {attempt + 1}/{max_retries + 1} failed for "
                            f"{func.__name__}: {e}. Retrying in {wait_time:.1f}s..."
                        )
                        time.sleep(wait_time)
                    else:
                        logger.error(
                            f"All {max_retries + 1} attempts failed for "
                            f"{func.__name__}: {e}"
                        )
            raise last_exception

        return wrapper

    return decorator


def extract_json_from_response(text: str) -> dict:
    """
    Robustly extract JSON from an LLM response.

    Handles common cases:
    - Clean JSON
    - JSON wrapped in ```json ... ``` markdown fences
    - JSON embedded in prose text
    - JSON with trailing commas (cleaned)

    Args:
        text: Raw LLM response text.

    Returns:
        Parsed JSON as a dictionary.

    Raises:
        ValueError: If no valid JSON could be extracted.
    """
    if not text or not text.strip():
        raise ValueError("Empty response text")

    # Step 1: Try direct parse
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Step 2: Try extracting from markdown code fence
    fence_pattern = r"```(?:json)?\s*\n?(.*?)\n?\s*```"
    fence_matches = re.findall(fence_pattern, text, re.DOTALL)
    for match in fence_matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    # Step 3: Try finding JSON object in the text
    # Look for the outermost { ... } pair
    brace_depth = 0
    start_idx = None
    for i, char in enumerate(text):
        if char == "{":
            if brace_depth == 0:
                start_idx = i
            brace_depth += 1
        elif char == "}":
            brace_depth -= 1
            if brace_depth == 0 and start_idx is not None:
                candidate = text[start_idx : i + 1]
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    # Try cleaning trailing commas
                    cleaned = re.sub(
                        r",\s*([}\]])", r"\1", candidate
                    )
                    try:
                        return json.loads(cleaned)
                    except json.JSONDecodeError:
                        start_idx = None
                        continue

    raise ValueError(f"Could not extract valid JSON from response: {text[:200]}...")


def compute_text_hash(text: str) -> str:
    """
    Compute a SHA-256 hash of the given text.

    Used as a cache key for embeddings to avoid recomputation
    when the same resume text is processed again.

    Args:
        text: Input text to hash.

    Returns:
        Hex digest of the SHA-256 hash.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_scores(scores: list[float]) -> list[float]:
    """
    Min-max normalize a list of scores to the [0, 10] range.

    If all scores are identical, returns a list of 5.0 values.

    Args:
        scores: List of raw scores.

    Returns:
        List of normalized scores in [0, 10].
    """
    if not scores:
        return []

    min_score = min(scores)
    max_score = max(scores)

    # If all scores are the same, return midpoint
    if max_score == min_score:
        return [5.0] * len(scores)

    return [
        round(((s - min_score) / (max_score - min_score)) * 10, 2)
        for s in scores
    ]


def clean_text(text: str) -> str:
    """
    Clean extracted text by removing excessive whitespace
    and control characters.

    Args:
        text: Raw text from PDF extraction.

    Returns:
        Cleaned text.
    """
    if not text:
        return ""

    # Remove null bytes and other control characters (keep newlines/tabs)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", "", text)

    # Collapse multiple whitespace (except newlines) into single space
    text = re.sub(r"[^\S\n]+", " ", text)

    # Collapse 3+ consecutive newlines into 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip leading/trailing whitespace
    text = text.strip()

    return text
