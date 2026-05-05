"""
FastAPI Application Entry Point.

Sets up the FastAPI app with:
- CORS middleware
- Static file serving for the frontend
- API router registration
- Logging configuration
"""

import logging
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.config import STATIC_DIR, RESUMES_DIR
from app.routers.screening import router as screening_router

# ─── Logging Setup ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-8s │ %(name)-30s │ %(message)s",
    datefmt="%H:%M:%S",
)

# Quiet down noisy loggers
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("httpx").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


# ─── Lifespan ────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize resources on startup, clean up on shutdown."""
    RESUMES_DIR.mkdir(exist_ok=True)
    logger.info("=" * 60)
    logger.info("  AI Resume Screening Agent v1.0.0")
    logger.info("  Frontend: http://localhost:8000")
    logger.info("  API Docs: http://localhost:8000/docs")
    logger.info("=" * 60)
    yield


# ─── FastAPI App ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="AI Resume Screening Agent",
    description=(
        "An intelligent recruitment system that accepts resume PDFs and a job "
        "description, then ranks candidates using Gemini AI embeddings, FAISS "
        "similarity search, and deep LLM evaluation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ─── Middleware ──────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── API Routes ──────────────────────────────────────────────────────────────
app.include_router(screening_router, prefix="/api")

# ─── Static Files (Frontend) ────────────────────────────────────────────────
STATIC_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serve the frontend HTML page."""
    index_path = STATIC_DIR / "index.html"
    if index_path.exists():
        return FileResponse(str(index_path))
    return {"message": "AI Resume Screening Agent API. Visit /docs for API documentation."}
