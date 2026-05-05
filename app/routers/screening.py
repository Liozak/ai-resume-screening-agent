"""
FastAPI Router for Resume Screening Endpoints.

Provides:
- POST /upload-resumes — Upload PDF resume files
- POST /analyze — Run full screening pipeline
- GET /results — Retrieve latest results
"""

import logging
import shutil
from pathlib import Path

from fastapi import APIRouter, UploadFile, File, HTTPException

from app.config import RESUMES_DIR, TOP_K_DEFAULT
from app.models import (
    AnalyzeRequest,
    UploadResponse,
    AnalysisResponse,
    CandidateEvaluation,
    ErrorResponse,
)
from app.services.pdf_parser import extract_text_from_pdf, load_resumes_from_folder
from app.services.ranking import rank_candidates
from app.services.evaluator import evaluate_all_candidates

logger = logging.getLogger(__name__)

router = APIRouter(prefix="", tags=["Resume Screening"])

# In-memory store for resumes and latest results
_uploaded_resumes: list[dict] = []
_latest_results: AnalysisResponse | None = None


@router.post(
    "/upload-resumes",
    response_model=UploadResponse,
    summary="Upload resume PDF files",
    description="Upload one or more PDF resume files for screening.",
)
async def upload_resumes(
    files: list[UploadFile] = File(..., description="PDF resume files"),
):
    """
    Upload multiple PDF resume files.

    Files are saved to the resumes/ directory and text is extracted
    immediately. Only valid PDFs with extractable text are kept.
    """
    global _uploaded_resumes

    if not files:
        raise HTTPException(status_code=400, detail="No files provided")

    filenames = []
    errors = []

    for file in files:
        # Validate file type
        if not file.filename.lower().endswith(".pdf"):
            errors.append(f"{file.filename}: Not a PDF file")
            continue

        # Save file to resumes directory
        file_path = RESUMES_DIR / file.filename
        try:
            with open(file_path, "wb") as f:
                content = await file.read()
                f.write(content)

            # Extract text immediately
            text = extract_text_from_pdf(file_path)
            if text:
                _uploaded_resumes.append({
                    "filename": file.filename,
                    "text": text,
                })
                filenames.append(file.filename)
                logger.info(f"✅ Uploaded and parsed: {file.filename}")
            else:
                errors.append(
                    f"{file.filename}: Could not extract text (empty or corrupted)"
                )
                logger.warning(f"❌ Failed to extract text: {file.filename}")

        except Exception as e:
            errors.append(f"{file.filename}: {str(e)}")
            logger.error(f"Error processing {file.filename}: {e}")

    if not filenames:
        raise HTTPException(
            status_code=400,
            detail=f"No valid resumes could be processed. Errors: {errors}",
        )

    return UploadResponse(
        message=f"Successfully uploaded {len(filenames)} resume(s)",
        total_uploaded=len(filenames),
        filenames=filenames,
        errors=errors,
    )


@router.post(
    "/analyze",
    response_model=AnalysisResponse,
    summary="Analyze and rank candidates",
    description=(
        "Run the full screening pipeline: embed resumes, compute similarity, "
        "evaluate with Gemini, and rank candidates."
    ),
    responses={400: {"model": ErrorResponse}},
)
async def analyze_candidates(request: AnalyzeRequest):
    """
    Run the complete resume screening pipeline.

    1. Embeds all uploaded resumes and the job description
    2. Performs FAISS similarity search for top-k candidates
    3. Evaluates each top candidate with Gemini LLM
    4. Ranks candidates by weighted score
    5. Optionally filters by threshold score
    """
    global _latest_results

    if not _uploaded_resumes:
        raise HTTPException(
            status_code=400,
            detail=(
                "No resumes uploaded. Please upload resumes first "
                "using POST /upload-resumes"
            ),
        )

    logger.info(
        f"Starting analysis: {len(_uploaded_resumes)} resumes, "
        f"top_k={request.top_k}, threshold={request.threshold_score}"
    )

    try:
        # Step 1: Rank by similarity
        top_k = min(request.top_k, len(_uploaded_resumes))
        ranked = rank_candidates(
            resumes=_uploaded_resumes,
            job_description=request.job_description,
            top_k=top_k,
        )

        # Step 2: Deep evaluation with Gemini
        eval_results = evaluate_all_candidates(
            ranked_candidates=ranked,
            job_description=request.job_description,
            threshold_score=request.threshold_score,
        )

        # Step 3: Build response
        candidates = []
        for c in eval_results["candidates"]:
            candidates.append(
                CandidateEvaluation(
                    rank=c["rank"],
                    filename=c["filename"],
                    name=c["name"],
                    similarity_score=round(c["similarity_score"], 4),
                    skills_score=c["skills_score"],
                    experience_score=c["experience_score"],
                    projects_score=c["projects_score"],
                    weighted_score=c["weighted_score"],
                    skills=c["skills"],
                    strengths=c["strengths"],
                    weaknesses=c["weaknesses"],
                    skill_gaps=c["skill_gaps"],
                    final_summary=c["final_summary"],
                )
            )

        response = AnalysisResponse(
            job_description_preview=request.job_description[:200],
            total_resumes_processed=len(_uploaded_resumes),
            candidates_evaluated=len(candidates),
            threshold_applied=request.threshold_score,
            top_candidate_explanation=eval_results["top_candidate_explanation"],
            candidates=candidates,
        )

        # Cache the latest results
        _latest_results = response

        logger.info(
            f"Analysis complete: {len(candidates)} candidates evaluated"
        )
        return response

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Analysis failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Analysis failed: {str(e)}",
        )


@router.get(
    "/results",
    response_model=AnalysisResponse,
    summary="Get latest results",
    description="Retrieve the results from the most recent analysis.",
    responses={404: {"model": ErrorResponse}},
)
async def get_results():
    """
    Return the most recent analysis results.

    Results are stored in memory and persist until the server restarts
    or a new analysis is run.
    """
    if _latest_results is None:
        raise HTTPException(
            status_code=404,
            detail="No analysis results available. Run POST /analyze first.",
        )
    return _latest_results


@router.delete(
    "/reset",
    summary="Reset all data",
    description="Clear all uploaded resumes and cached results.",
)
async def reset_data():
    """Clear all uploaded resumes and analysis results."""
    global _uploaded_resumes, _latest_results
    _uploaded_resumes = []
    _latest_results = None

    # Clear the resumes directory
    if RESUMES_DIR.exists():
        for f in RESUMES_DIR.glob("*.pdf"):
            f.unlink()

    logger.info("All data reset")
    return {"message": "All data cleared successfully"}
