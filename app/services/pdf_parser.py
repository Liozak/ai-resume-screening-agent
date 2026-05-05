"""
PDF Parser Service.

Handles extraction of text from PDF resume files, with graceful
error handling for corrupted or empty files.
"""

import logging
from pathlib import Path

from pypdf import PdfReader

from app.utils.helpers import clean_text

logger = logging.getLogger(__name__)


def extract_text_from_pdf(file_path: str | Path) -> str:
    """
    Extract all text content from a PDF file.

    Reads each page and concatenates the text. Handles corrupted
    or password-protected PDFs gracefully by returning empty string.

    Args:
        file_path: Path to the PDF file.

    Returns:
        Extracted and cleaned text, or empty string on failure.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        logger.error(f"PDF file not found: {file_path}")
        return ""

    if not file_path.suffix.lower() == ".pdf":
        logger.error(f"Not a PDF file: {file_path}")
        return ""

    try:
        reader = PdfReader(str(file_path))

        # Check if PDF is encrypted
        if reader.is_encrypted:
            try:
                reader.decrypt("")  # Try empty password
            except Exception:
                logger.warning(f"Cannot decrypt PDF: {file_path.name}")
                return ""

        # Extract text from all pages
        text_parts = []
        for page_num, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text()
                if page_text:
                    text_parts.append(page_text)
            except Exception as e:
                logger.warning(
                    f"Failed to extract page {page_num + 1} from "
                    f"{file_path.name}: {e}"
                )
                continue

        raw_text = "\n".join(text_parts)

        if not raw_text.strip():
            logger.warning(f"No text extracted from PDF: {file_path.name}")
            return ""

        return clean_text(raw_text)

    except Exception as e:
        logger.error(f"Failed to read PDF {file_path.name}: {e}")
        return ""


def load_resumes_from_folder(folder: str | Path) -> list[dict]:
    """
    Load and extract text from all PDF files in a folder.

    Args:
        folder: Path to the folder containing PDF resumes.

    Returns:
        List of dicts with keys: 'filename', 'text'.
        Only includes PDFs that yielded non-empty text.
    """
    folder = Path(folder)

    if not folder.exists():
        logger.error(f"Resume folder not found: {folder}")
        return []

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in: {folder}")
        return []

    logger.info(f"Found {len(pdf_files)} PDF file(s) in {folder}")

    resumes = []
    for pdf_path in pdf_files:
        text = extract_text_from_pdf(pdf_path)
        if text:
            resumes.append({
                "filename": pdf_path.name,
                "text": text,
            })
            logger.info(
                f"✅ Extracted {len(text)} chars from {pdf_path.name}"
            )
        else:
            logger.warning(f"❌ Skipping empty/corrupted: {pdf_path.name}")

    logger.info(
        f"Successfully loaded {len(resumes)}/{len(pdf_files)} resumes"
    )
    return resumes
