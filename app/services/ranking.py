"""
Ranking Pipeline Service.

Orchestrates the full similarity-based ranking flow:
1. Embed the job description
2. Embed all resumes (with caching)
3. Build a FAISS index
4. Search for top-k most similar resumes
5. Return ranked candidates with similarity scores
"""

import logging
import numpy as np

from app.services.embedding import get_embedding, build_faiss_index, search_similar
from app.utils.helpers import compute_text_hash

logger = logging.getLogger(__name__)


def rank_candidates(
    resumes: list[dict],
    job_description: str,
    top_k: int = 5,
) -> list[dict]:
    """
    Rank resumes by similarity to a job description.

    Uses Gemini embeddings and FAISS to find the most relevant
    candidates based on vector similarity.

    Args:
        resumes: List of dicts with 'filename' and 'text' keys.
        job_description: The job description text.
        top_k: Number of top candidates to return.

    Returns:
        List of dicts with keys:
        - 'filename': Resume filename
        - 'text': Resume text
        - 'similarity_score': Cosine similarity to job description (0-1)
        - 'text_hash': Hash of the resume text
        Sorted by similarity_score descending.
    """
    if not resumes:
        logger.warning("No resumes provided for ranking")
        return []

    logger.info(f"Ranking {len(resumes)} resumes against job description")

    # Step 1: Embed the job description
    logger.info("Embedding job description...")
    jd_embedding = get_embedding(job_description)

    # Step 2: Embed all resumes
    logger.info("Embedding resumes...")
    resume_embeddings = []
    for i, resume in enumerate(resumes):
        logger.info(
            f"  Embedding resume {i + 1}/{len(resumes)}: {resume['filename']}"
        )
        embedding = get_embedding(resume["text"])
        resume_embeddings.append(embedding)

    # Step 3: Build FAISS index
    logger.info("Building FAISS index...")
    index = build_faiss_index(resume_embeddings)

    # Step 4: Search for top-k similar resumes
    top_k_actual = min(top_k, len(resumes))
    distances, indices = search_similar(index, jd_embedding, k=top_k_actual)

    # Step 5: Build ranked results
    ranked = []
    for rank_pos, (idx, score) in enumerate(
        zip(indices[0], distances[0])
    ):
        idx = int(idx)
        resume = resumes[idx]
        ranked.append({
            "filename": resume["filename"],
            "text": resume["text"],
            "similarity_score": float(np.clip(score, 0.0, 1.0)),
            "text_hash": compute_text_hash(resume["text"]),
        })
        logger.info(
            f"  Rank {rank_pos + 1}: {resume['filename']} "
            f"(similarity: {score:.4f})"
        )

    return ranked
