"""
Configuration module for the AI Resume Screening Agent.

Loads environment variables and defines constants used across the application.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent
RESUMES_DIR = BASE_DIR / "resumes"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Create resumes directory if it doesn't exist
RESUMES_DIR.mkdir(exist_ok=True)

# ─── Gemini API ──────────────────────────────────────────────────────────────
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")

# Model names
EMBEDDING_MODEL = "gemini-embedding-2"
LLM_MODEL = "gemini-2.5-flash"

# Embedding configuration
EMBEDDING_DIM = 768  # Using MRL truncation for efficiency

# ─── Ranking Configuration ───────────────────────────────────────────────────
TOP_K_DEFAULT = 5  # Default number of top candidates to return

# Scoring weights (must sum to 1.0)
SKILLS_WEIGHT = 0.40
EXPERIENCE_WEIGHT = 0.30
PROJECTS_WEIGHT = 0.30

# ─── Text Processing ────────────────────────────────────────────────────────
MAX_CHUNK_CHARS = 8000  # Max characters per chunk for embedding
MAX_RESUME_CHARS = 50000  # Truncate extremely long resumes

# ─── Retry Configuration ────────────────────────────────────────────────────
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2  # Exponential backoff base in seconds

# ─── Validation ─────────────────────────────────────────────────────────────
if not GEMINI_API_KEY:
    print("⚠️  WARNING: GEMINI_API_KEY is not set. Set it in your .env file.")
