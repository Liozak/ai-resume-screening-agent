"""
Integration tests for the AI Resume Screening Agent API.

Tests the core API endpoints using FastAPI's TestClient.
Note: These tests require a valid GEMINI_API_KEY for full integration testing.
Unit tests for PDF parsing and helpers run without API access.
"""

import os
import json
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# ─── Unit Tests (No API key needed) ─────────────────────────────────

class TestHelpers:
    """Tests for utility helper functions."""

    def test_clean_text(self):
        from app.utils.helpers import clean_text
        raw = "  Hello \x00 World  \n\n\n\nTest  "
        result = clean_text(raw)
        assert "\x00" not in result
        assert "Hello" in result
        assert "World" in result

    def test_clean_text_empty(self):
        from app.utils.helpers import clean_text
        assert clean_text("") == ""
        assert clean_text(None) == ""

    def test_compute_text_hash(self):
        from app.utils.helpers import compute_text_hash
        h1 = compute_text_hash("hello")
        h2 = compute_text_hash("hello")
        h3 = compute_text_hash("world")
        assert h1 == h2
        assert h1 != h3
        assert len(h1) == 64  # SHA-256 hex digest

    def test_normalize_scores(self):
        from app.utils.helpers import normalize_scores
        scores = [2.0, 5.0, 8.0]
        normed = normalize_scores(scores)
        assert normed[0] == 0.0
        assert normed[2] == 10.0
        assert 0 <= normed[1] <= 10

    def test_normalize_scores_identical(self):
        from app.utils.helpers import normalize_scores
        assert normalize_scores([5.0, 5.0, 5.0]) == [5.0, 5.0, 5.0]

    def test_normalize_scores_empty(self):
        from app.utils.helpers import normalize_scores
        assert normalize_scores([]) == []

    def test_extract_json_clean(self):
        from app.utils.helpers import extract_json_from_response
        result = extract_json_from_response('{"name": "test", "score": 5}')
        assert result["name"] == "test"
        assert result["score"] == 5

    def test_extract_json_markdown_fence(self):
        from app.utils.helpers import extract_json_from_response
        text = '```json\n{"name": "test"}\n```'
        result = extract_json_from_response(text)
        assert result["name"] == "test"

    def test_extract_json_embedded(self):
        from app.utils.helpers import extract_json_from_response
        text = 'Here is the result: {"name": "test"} and some more text.'
        result = extract_json_from_response(text)
        assert result["name"] == "test"

    def test_extract_json_invalid_raises(self):
        from app.utils.helpers import extract_json_from_response
        with pytest.raises(ValueError):
            extract_json_from_response("no json here")

    def test_extract_json_empty_raises(self):
        from app.utils.helpers import extract_json_from_response
        with pytest.raises(ValueError):
            extract_json_from_response("")


class TestPdfParser:
    """Tests for PDF parsing functionality."""

    def test_extract_nonexistent_file(self):
        from app.services.pdf_parser import extract_text_from_pdf
        result = extract_text_from_pdf("/nonexistent/path.pdf")
        assert result == ""

    def test_extract_non_pdf_file(self):
        from app.services.pdf_parser import extract_text_from_pdf
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
            f.write(b"not a pdf")
            f.flush()
            result = extract_text_from_pdf(f.name)
            assert result == ""
        os.unlink(f.name)

    def test_load_empty_folder(self):
        from app.services.pdf_parser import load_resumes_from_folder
        with tempfile.TemporaryDirectory() as td:
            result = load_resumes_from_folder(td)
            assert result == []

    def test_load_nonexistent_folder(self):
        from app.services.pdf_parser import load_resumes_from_folder
        result = load_resumes_from_folder("/nonexistent/folder")
        assert result == []


class TestEmbeddingCache:
    """Tests for the embedding cache."""

    def test_cache_set_get(self):
        import numpy as np
        from app.services.cache import EmbeddingCache
        cache = EmbeddingCache()
        vec = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        cache.set("test_hash", vec)
        result = cache.get("test_hash")
        assert result is not None
        assert np.allclose(result, vec)

    def test_cache_miss(self):
        from app.services.cache import EmbeddingCache
        cache = EmbeddingCache()
        assert cache.get("nonexistent") is None

    def test_cache_clear(self):
        import numpy as np
        from app.services.cache import EmbeddingCache
        cache = EmbeddingCache()
        cache.set("k1", np.zeros(3, dtype=np.float32))
        cache.clear()
        assert cache.size == 0

    def test_cache_stats(self):
        import numpy as np
        from app.services.cache import EmbeddingCache
        cache = EmbeddingCache()
        cache.set("k1", np.zeros(3, dtype=np.float32))
        cache.get("k1")  # hit
        cache.get("k2")  # miss
        stats = cache.stats
        assert stats["hits"] == 1
        assert stats["misses"] == 1


class TestModels:
    """Tests for Pydantic models."""

    def test_analyze_request_validation(self):
        from app.models import AnalyzeRequest
        req = AnalyzeRequest(
            job_description="A" * 50,
            top_k=3,
            threshold_score=5.0,
        )
        assert req.top_k == 3
        assert req.threshold_score == 5.0

    def test_analyze_request_short_jd_fails(self):
        from app.models import AnalyzeRequest
        with pytest.raises(Exception):
            AnalyzeRequest(job_description="too short", top_k=5)


class TestEvaluator:
    """Tests for evaluator helper functions (no API calls)."""

    def test_compute_weighted_score(self):
        from app.services.evaluator import compute_weighted_score
        result = compute_weighted_score({
            "skills_score": 10,
            "experience_score": 10,
            "projects_score": 10,
        })
        assert result == 10.0

    def test_compute_weighted_score_weights(self):
        from app.services.evaluator import compute_weighted_score
        result = compute_weighted_score({
            "skills_score": 10,
            "experience_score": 0,
            "projects_score": 0,
        })
        assert result == 4.0  # 40% of 10

    def test_compute_weighted_score_missing(self):
        from app.services.evaluator import compute_weighted_score
        result = compute_weighted_score({})
        assert result == 0.0


# ─── API Integration Tests ──────────────────────────────────────────

class TestAPI:
    """
    Integration tests for the FastAPI endpoints.
    Tests that don't require actual Gemini API calls.
    """

    @pytest.fixture
    def client(self):
        from app.main import app
        return TestClient(app)

    def test_root_serves_frontend(self, client):
        res = client.get("/")
        assert res.status_code == 200

    def test_results_empty(self, client):
        res = client.get("/api/results")
        assert res.status_code == 404

    def test_upload_no_files(self, client):
        res = client.post("/api/upload-resumes")
        assert res.status_code == 422  # Validation error

    def test_analyze_no_resumes(self, client):
        res = client.post("/api/analyze", json={
            "job_description": "A" * 100,
            "top_k": 5,
        })
        # Should fail because no resumes uploaded
        assert res.status_code == 400

    def test_docs_endpoint(self, client):
        res = client.get("/docs")
        assert res.status_code == 200
