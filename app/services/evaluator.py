"""
Gemini LLM Evaluation Service.

Uses Gemini (gemini-2.5-flash) to deeply evaluate each candidate resume
against a job description, producing structured scores and analysis.
"""

import logging
import json
from google import genai

from app.config import (
    GEMINI_API_KEY,
    LLM_MODEL,
    SKILLS_WEIGHT,
    EXPERIENCE_WEIGHT,
    PROJECTS_WEIGHT,
    MAX_RETRIES,
)
from app.utils.helpers import extract_json_from_response, retry_with_backoff

logger = logging.getLogger(__name__)

# Initialize Gemini client (reuses the one from embedding if already created)
_client: genai.Client | None = None


def _get_client() -> genai.Client:
    """Get or create the Gemini API client for evaluation."""
    global _client
    if _client is None:
        if not GEMINI_API_KEY:
            raise ValueError("GEMINI_API_KEY is not set.")
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


# ─── Evaluation Prompt ───────────────────────────────────────────────────────

EVALUATION_PROMPT = """You are an expert AI recruitment analyst. Your task is to evaluate a candidate's resume against a specific job description.

## JOB DESCRIPTION:
{job_description}

## CANDIDATE RESUME:
{resume_text}

## INSTRUCTIONS:
Analyze this resume carefully against the job description. Evaluate the candidate on THREE dimensions:

1. **Skills Match** (0-10): How well do the candidate's technical and soft skills match the job requirements?
2. **Experience Relevance** (0-10): How relevant is the candidate's work experience to this role?
3. **Project Relevance** (0-10): How relevant are the candidate's projects and accomplishments to this role?

Also identify:
- The candidate's name (from the resume, if visible)
- Key skills found in the resume
- Top strengths for this specific role
- Weaknesses or gaps for this specific role
- Specific skill gaps (skills required by the job but missing from the resume)
- A final summary assessment

## OUTPUT FORMAT:
You MUST respond with ONLY valid JSON in this exact format (no extra text before or after):

{{
    "name": "Candidate Full Name or Unknown",
    "skills_score": <number 0-10>,
    "experience_score": <number 0-10>,
    "projects_score": <number 0-10>,
    "skills": ["skill1", "skill2", "skill3"],
    "strengths": ["strength1", "strength2", "strength3"],
    "weaknesses": ["weakness1", "weakness2"],
    "skill_gaps": ["missing_skill1", "missing_skill2"],
    "final_summary": "2-3 sentence assessment of the candidate's fit for this role."
}}

IMPORTANT: Return ONLY the JSON object. No markdown, no explanations, no preamble.
"""

# ─── Top Candidate Explanation Prompt ────────────────────────────────────────

EXPLANATION_PROMPT = """You are an expert recruitment analyst. A candidate has been ranked #1 for a position.

## JOB DESCRIPTION:
{job_description}

## TOP CANDIDATE'S RESUME:
{resume_text}

## CANDIDATE'S EVALUATION SCORES:
- Skills Match: {skills_score}/10
- Experience Relevance: {experience_score}/10
- Project Relevance: {projects_score}/10
- Weighted Score: {weighted_score}/10

## TASK:
Write a concise but compelling explanation (3-5 sentences) of WHY this candidate ranked #1.
Focus on specific skills, experiences, and projects that make them the best fit.
Be specific — reference actual items from their resume.

Respond with ONLY the explanation text, no JSON or formatting.
"""


def evaluate_candidate(resume_text: str, job_description: str) -> dict:
    """
    Evaluate a single candidate's resume against a job description using Gemini.

    Sends a structured prompt to the LLM and parses the JSON response.
    Retries up to MAX_RETRIES times if JSON parsing fails.

    Args:
        resume_text: The candidate's resume text.
        job_description: The job description to evaluate against.

    Returns:
        Dictionary with evaluation results including scores and analysis.
    """
    client = _get_client()

    prompt = EVALUATION_PROMPT.format(
        job_description=job_description,
        resume_text=resume_text[:15000],  # Truncate very long resumes
    )

    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
            )

            raw_text = response.text
            result = extract_json_from_response(raw_text)

            # Validate required fields
            validated = {
                "name": str(result.get("name", "Unknown")),
                "skills_score": float(
                    min(10, max(0, result.get("skills_score", 0)))
                ),
                "experience_score": float(
                    min(10, max(0, result.get("experience_score", 0)))
                ),
                "projects_score": float(
                    min(10, max(0, result.get("projects_score", 0)))
                ),
                "skills": list(result.get("skills", [])),
                "strengths": list(result.get("strengths", [])),
                "weaknesses": list(result.get("weaknesses", [])),
                "skill_gaps": list(result.get("skill_gaps", [])),
                "final_summary": str(result.get("final_summary", "")),
            }

            logger.info(
                f"Evaluated {validated['name']}: "
                f"skills={validated['skills_score']}, "
                f"exp={validated['experience_score']}, "
                f"projects={validated['projects_score']}"
            )
            return validated

        except (ValueError, KeyError, json.JSONDecodeError) as e:
            last_error = e
            logger.warning(
                f"Attempt {attempt + 1}/{MAX_RETRIES}: "
                f"Failed to parse evaluation response: {e}"
            )
            continue
        except Exception as e:
            last_error = e
            logger.error(f"Gemini API error: {e}")
            if attempt < MAX_RETRIES - 1:
                import time
                time.sleep(2 ** attempt)
            continue

    # All retries failed — return default scores
    logger.error(
        f"All {MAX_RETRIES} evaluation attempts failed: {last_error}"
    )
    return {
        "name": "Unknown",
        "skills_score": 0.0,
        "experience_score": 0.0,
        "projects_score": 0.0,
        "skills": [],
        "strengths": [],
        "weaknesses": ["Evaluation failed — could not parse LLM response"],
        "skill_gaps": [],
        "final_summary": f"Evaluation failed after {MAX_RETRIES} attempts.",
    }


def compute_weighted_score(evaluation: dict) -> float:
    """
    Compute the weighted score from individual dimension scores.

    Weights: Skills 40%, Experience 30%, Projects 30%.

    Args:
        evaluation: Dictionary with skills_score, experience_score, projects_score.

    Returns:
        Weighted score (0-10), rounded to 2 decimal places.
    """
    score = (
        SKILLS_WEIGHT * evaluation.get("skills_score", 0)
        + EXPERIENCE_WEIGHT * evaluation.get("experience_score", 0)
        + PROJECTS_WEIGHT * evaluation.get("projects_score", 0)
    )
    return round(score, 2)


def generate_top_candidate_explanation(
    candidate_eval: dict,
    resume_text: str,
    job_description: str,
) -> str:
    """
    Generate a detailed explanation of why the #1 candidate ranked highest.

    Args:
        candidate_eval: Evaluation dict for the top candidate.
        resume_text: The top candidate's resume text.
        job_description: The job description.

    Returns:
        Explanation string.
    """
    client = _get_client()

    prompt = EXPLANATION_PROMPT.format(
        job_description=job_description,
        resume_text=resume_text[:10000],
        skills_score=candidate_eval.get("skills_score", 0),
        experience_score=candidate_eval.get("experience_score", 0),
        projects_score=candidate_eval.get("projects_score", 0),
        weighted_score=candidate_eval.get("weighted_score", 0),
    )

    try:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=prompt,
        )
        explanation = response.text.strip()
        logger.info("Generated top candidate explanation")
        return explanation
    except Exception as e:
        logger.error(f"Failed to generate explanation: {e}")
        return (
            f"This candidate ranked #1 with a weighted score of "
            f"{candidate_eval.get('weighted_score', 0)}/10, demonstrating "
            f"the strongest overall match across skills, experience, and projects."
        )


def evaluate_all_candidates(
    ranked_candidates: list[dict],
    job_description: str,
    threshold_score: float | None = None,
) -> dict:
    """
    Evaluate all ranked candidates using Gemini LLM.

    Performs deep evaluation on each candidate, computes weighted scores,
    sorts by score, and optionally filters by threshold.

    Args:
        ranked_candidates: List from ranking pipeline with 'filename', 'text',
                          'similarity_score' keys.
        job_description: The job description text.
        threshold_score: Optional minimum weighted score to include a candidate.

    Returns:
        Dictionary with:
        - 'candidates': List of fully evaluated candidates, sorted by score.
        - 'top_candidate_explanation': Explanation for why #1 ranked highest.
    """
    if not ranked_candidates:
        return {"candidates": [], "top_candidate_explanation": ""}

    logger.info(f"Evaluating {len(ranked_candidates)} candidates with Gemini...")

    evaluated = []
    for i, candidate in enumerate(ranked_candidates):
        logger.info(
            f"Evaluating candidate {i + 1}/{len(ranked_candidates)}: "
            f"{candidate['filename']}"
        )

        # Deep evaluation via Gemini
        eval_result = evaluate_candidate(
            resume_text=candidate["text"],
            job_description=job_description,
        )

        # Compute weighted score
        weighted_score = compute_weighted_score(eval_result)

        evaluated.append({
            "filename": candidate["filename"],
            "text": candidate["text"],
            "similarity_score": candidate["similarity_score"],
            "name": eval_result["name"],
            "skills_score": eval_result["skills_score"],
            "experience_score": eval_result["experience_score"],
            "projects_score": eval_result["projects_score"],
            "weighted_score": weighted_score,
            "skills": eval_result["skills"],
            "strengths": eval_result["strengths"],
            "weaknesses": eval_result["weaknesses"],
            "skill_gaps": eval_result["skill_gaps"],
            "final_summary": eval_result["final_summary"],
        })

    # Sort by weighted score (descending)
    evaluated.sort(key=lambda x: x["weighted_score"], reverse=True)

    # Apply threshold filter if specified
    if threshold_score is not None:
        before_count = len(evaluated)
        evaluated = [
            c for c in evaluated if c["weighted_score"] >= threshold_score
        ]
        filtered_count = before_count - len(evaluated)
        if filtered_count > 0:
            logger.info(
                f"Filtered out {filtered_count} candidates below "
                f"threshold score {threshold_score}"
            )

    # Assign final ranks
    for i, candidate in enumerate(evaluated):
        candidate["rank"] = i + 1

    # Generate explanation for the top candidate
    top_explanation = ""
    if evaluated:
        top = evaluated[0]
        top_explanation = generate_top_candidate_explanation(
            candidate_eval=top,
            resume_text=top["text"],
            job_description=job_description,
        )

    logger.info(
        f"Evaluation complete. {len(evaluated)} candidates ranked."
    )

    return {
        "candidates": evaluated,
        "top_candidate_explanation": top_explanation,
    }
