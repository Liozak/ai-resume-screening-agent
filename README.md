<div align="center">

# 🎯 ResumeRadar

**AI-powered candidate screening that actually works.**

Drop in resumes. Paste a job description. Get ranked, scored, explainable results — in seconds.

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Gemini](https://img.shields.io/badge/Gemini_2.5-Flash-DC3230?style=flat-square&logo=google&logoColor=white)](https://ai.google.dev)
[![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-7A1FA2?style=flat-square)](https://github.com/facebookresearch/faiss)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

</div>

---

## The Problem

Recruiters spend **23 hours** screening resumes for a single hire. Most ATS tools just do keyword matching — they miss context, projects, and transferable skills.

**ResumeRadar** uses semantic embeddings + LLM reasoning to actually *understand* resumes:

- **Embeddings** capture meaning, not just keywords — "built REST APIs" matches "API development experience"
- **LLM evaluation** reads like a human — assessing project impact, experience depth, and skill relevance
- **Explainable output** — you see exactly *why* each candidate scored the way they did

---

## How It Works

```
PDF Resumes ──► Text Extraction ──► Gemini Embeddings ──► FAISS Index
                                                              │
Job Description ──► Embed ──► Similarity Search (Top-K) ─────┘
                                        │
                                        ▼
                              Gemini Deep Evaluation
                              (Skills · Experience · Projects)
                                        │
                                        ▼
                              Weighted Scoring & Ranking
                              with Skill Gap Analysis
```

**Three-stage pipeline:**

| Stage | What Happens | Tech |
|:------|:-------------|:-----|
| **Embed** | Resumes & JD converted to 768-dim vectors | `gemini-embedding-2` |
| **Search** | Top-K candidates by cosine similarity | FAISS `IndexFlatIP` |
| **Evaluate** | Deep analysis with structured JSON output | `gemini-2.5-flash` |

---

## Scoring

Every candidate is scored on three weighted dimensions:

```
Final Score = (Skills × 0.4) + (Experience × 0.3) + (Projects × 0.3)
```

| Dimension | Weight | Evaluates |
|:----------|:-------|:----------|
| 🛠 **Skills Match** | 40% | Technical + soft skills vs. requirements |
| 💼 **Experience** | 30% | Years, relevance, seniority |
| 📂 **Projects** | 30% | Impact, relevance, complexity |

Each candidate also gets: skill gap analysis, strengths, weaknesses, and a summary.

---

## Quick Start

### Prerequisites
- Python 3.11+
- [Gemini API key](https://aistudio.google.com/apikey) (free tier works)

### Setup

```bash
# Clone
git clone https://github.com/YOUR_USERNAME/resume-radar.git
cd resume-radar

# Install
pip install -r requirements.txt

# Configure
cp .env.example .env
# Edit .env → add your GEMINI_API_KEY

# Run
python run.py
```

Open **http://localhost:8000** → upload resumes → paste job description → get results.

---

## API

Four endpoints. That's it.

```
POST /api/upload-resumes    Upload PDF files
POST /api/analyze           Run the screening pipeline
GET  /api/results           Get latest results
DELETE /api/reset           Clear everything
```

### Example

```bash
# Upload
curl -X POST http://localhost:8000/api/upload-resumes \
  -F "files=@alice_resume.pdf" \
  -F "files=@bob_resume.pdf"

# Analyze
curl -X POST http://localhost:8000/api/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "job_description": "Senior Python Developer with 5+ years...",
    "top_k": 3,
    "threshold_score": 5.0
  }'
```

### Response

```json
{
  "candidates": [
    {
      "rank": 1,
      "name": "Alice Chen",
      "weighted_score": 8.55,
      "skills_score": 9.0,
      "experience_score": 8.5,
      "projects_score": 8.0,
      "similarity_score": 0.89,
      "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS"],
      "strengths": ["7 years Python backend", "ML deployment experience"],
      "weaknesses": ["No Kafka experience"],
      "skill_gaps": ["Kafka", "GraphQL"],
      "final_summary": "Excellent fit. Strong backend + ML skills."
    }
  ],
  "top_candidate_explanation": "Alice ranked #1 due to her 7 years of Python..."
}
```

Full interactive docs at **http://localhost:8000/docs**

---

## Project Structure

```
├── app/
│   ├── main.py              # FastAPI app with lifespan
│   ├── config.py            # All settings in one place
│   ├── models.py            # Pydantic schemas
│   ├── routers/
│   │   └── screening.py     # 4 API endpoints
│   ├── services/
│   │   ├── pdf_parser.py    # pypdf text extraction
│   │   ├── embedding.py     # Gemini embeddings + FAISS
│   │   ├── ranking.py       # Similarity ranking
│   │   ├── evaluator.py     # LLM evaluation + scoring
│   │   └── cache.py         # Embedding cache
│   ├── utils/
│   │   └── helpers.py       # Retry, JSON extraction, hashing
│   └── static/              # Frontend UI
├── sample_data/             # Test inputs + expected output
├── tests/                   # 29 tests
├── requirements.txt
├── run.py
└── .env.example
```

---

## Features

- ✅ Multi-PDF upload with drag & drop
- ✅ Semantic search (not keyword matching)
- ✅ Deep LLM evaluation with retry logic
- ✅ Weighted scoring (Skills 40% / Experience 30% / Projects 30%)
- ✅ Skill gap analysis per candidate
- ✅ Explainable #1 ranking
- ✅ Threshold filtering
- ✅ Embedding cache (avoids recomputation)
- ✅ Chunking for long resumes
- ✅ Graceful error handling (corrupted PDFs, API failures)
- ✅ Web UI + REST API + Swagger docs

---

## Tech Stack

| Component | Technology | Why |
|:----------|:-----------|:----|
| Language | Python 3.11+ | Ecosystem, ML libraries |
| API | FastAPI | Async, auto-docs, Pydantic |
| Embeddings | Gemini `gemini-embedding-2` | 768-dim, MRL support |
| LLM | Gemini `gemini-2.5-flash` | Fast, structured output |
| Vector Search | FAISS | Battle-tested, fast |
| PDF Parsing | pypdf | Lightweight, maintained |

---

## Configuration

All settings live in `app/config.py`:

| Setting | Default | Description |
|:--------|:--------|:------------|
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Embedding model |
| `LLM_MODEL` | `gemini-2.5-flash` | Evaluation model |
| `EMBEDDING_DIM` | `768` | Vector dimensions |
| `TOP_K_DEFAULT` | `5` | Default candidates returned |
| `SKILLS_WEIGHT` | `0.40` | Skills score weight |
| `EXPERIENCE_WEIGHT` | `0.30` | Experience score weight |
| `PROJECTS_WEIGHT` | `0.30` | Projects score weight |
| `MAX_RETRIES` | `3` | API retry attempts |

---

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

```
29 passed in 4.66s
```

---

## License

MIT — do whatever you want with it.
