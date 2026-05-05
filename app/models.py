"""
Pydantic data models for the AI Resume Screening Agent.

Defines request/response schemas for the API and internal data structures.
"""

from pydantic import BaseModel, Field


# ─── Internal Data Structures ────────────────────────────────────────────────

class ResumeData(BaseModel):
    """Represents a parsed resume with its extracted text."""
    filename: str = Field(..., description="Original PDF filename")
    text: str = Field(..., description="Extracted and cleaned text content")
    text_hash: str = Field(default="", description="SHA-256 hash of text for caching")


# ─── API Request Models ─────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    """Request body for the /analyze endpoint."""
    job_description: str = Field(
        ...,
        min_length=50,
        description="Full job description text to match candidates against"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Number of top candidates to return"
    )
    threshold_score: float | None = Field(
        default=None,
        ge=0.0,
        le=10.0,
        description="Minimum weighted score threshold. Candidates below this are filtered out."
    )


# ─── Candidate Evaluation Result ────────────────────────────────────────────

class CandidateEvaluation(BaseModel):
    """Structured evaluation result for a single candidate."""
    rank: int = Field(..., description="Final rank position (1 = best)")
    filename: str = Field(..., description="Source resume filename")
    name: str = Field(default="Unknown", description="Candidate name extracted from resume")

    # Scores
    similarity_score: float = Field(..., description="FAISS cosine similarity score (0-1)")
    skills_score: float = Field(default=0.0, ge=0, le=10, description="Skills match score (0-10)")
    experience_score: float = Field(default=0.0, ge=0, le=10, description="Experience relevance score (0-10)")
    projects_score: float = Field(default=0.0, ge=0, le=10, description="Project relevance score (0-10)")
    weighted_score: float = Field(default=0.0, ge=0, le=10, description="Final weighted score (0-10)")

    # Qualitative analysis
    skills: list[str] = Field(default_factory=list, description="Identified skills")
    strengths: list[str] = Field(default_factory=list, description="Key strengths")
    weaknesses: list[str] = Field(default_factory=list, description="Identified weaknesses")
    skill_gaps: list[str] = Field(default_factory=list, description="Skills missing for the role")
    final_summary: str = Field(default="", description="Overall assessment summary")


# ─── API Response Models ────────────────────────────────────────────────────

class UploadResponse(BaseModel):
    """Response from the /upload-resumes endpoint."""
    message: str
    total_uploaded: int
    filenames: list[str]
    errors: list[str] = Field(default_factory=list, description="Files that failed to process")


class AnalysisResponse(BaseModel):
    """Response from the /analyze and /results endpoints."""
    job_description_preview: str = Field(
        ..., description="First 200 chars of the job description"
    )
    total_resumes_processed: int
    candidates_evaluated: int
    threshold_applied: float | None = None
    top_candidate_explanation: str = Field(
        default="",
        description="Detailed explanation of why the #1 candidate ranked highest"
    )
    candidates: list[CandidateEvaluation] = Field(
        default_factory=list,
        description="Ranked list of evaluated candidates"
    )


class ErrorResponse(BaseModel):
    """Standard error response."""
    error: str
    detail: str = ""
