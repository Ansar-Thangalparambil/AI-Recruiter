"""
parser.py — Resume PDF Extraction Module
AI Brain for Modern Hiring | India.Runs Hackathon

Responsibility: Extract raw text + metadata from PDF resumes.
Pure extraction only — PII anonymization is handled downstream in engine.py.
"""

import os
import re
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from pypdf import PdfReader

# ── Logging setup ────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


# ── Data container for a parsed resume ───────────────────────────────────────
@dataclass
class ParsedResume:
    """Holds all extracted data for a single resume PDF."""
    file_name: str               # e.g. "john_doe.pdf"
    file_path: str               # absolute path to the PDF
    raw_text: str                # full extracted text (all pages joined)
    page_count: int              # number of pages in the PDF
    char_count: int              # character count of extracted text
    word_count: int              # word count of extracted text
    pages: list[str] = field(default_factory=list)   # per-page text list
    error: Optional[str] = None  # non-None if extraction failed/partially failed

    @property
    def is_valid(self) -> bool:
        """True if text was successfully extracted and is non-empty."""
        return bool(self.raw_text.strip()) and self.error is None

    def summary(self) -> str:
        """Human-readable one-liner for logging/display."""
        status = "✅" if self.is_valid else "⚠️"
        return (
            f"{status} {self.file_name} | "
            f"{self.page_count} pages | "
            f"{self.word_count} words | "
            f"{self.char_count} chars"
        )


# ── Core extraction logic ─────────────────────────────────────────────────────
def extract_text_from_pdf(pdf_path: str) -> ParsedResume:
    """
    Extract text from a single PDF file.

    Args:
        pdf_path: Path to the PDF file (string or Path-like).

    Returns:
        ParsedResume dataclass with extracted content and metadata.
        On failure, returns a ParsedResume with error field populated.
    """
    path = Path(pdf_path).resolve()
    file_name = path.name

    # Guard: file must exist
    if not path.exists():
        logger.warning(f"File not found: {pdf_path}")
        return ParsedResume(
            file_name=file_name,
            file_path=str(path),
            raw_text="",
            page_count=0,
            char_count=0,
            word_count=0,
            error=f"File not found: {pdf_path}",
        )

    # Guard: must be a PDF
    if path.suffix.lower() != ".pdf":
        logger.warning(f"Not a PDF file: {file_name}")
        return ParsedResume(
            file_name=file_name,
            file_path=str(path),
            raw_text="",
            page_count=0,
            char_count=0,
            word_count=0,
            error=f"Unsupported file type: {path.suffix}",
        )

    try:
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        pages_text = []

        for i, page in enumerate(reader.pages):
            try:
                page_text = page.extract_text() or ""
                pages_text.append(clean_text(page_text))
            except Exception as page_err:
                logger.warning(f"  ↳ Could not read page {i+1} of {file_name}: {page_err}")
                pages_text.append("")  # keep page slot, leave blank

        raw_text = "\n\n".join(pages_text).strip()

        # Warn if extraction yielded nothing (likely a scanned/image PDF)
        if not raw_text:
            logger.warning(
                f"⚠️  No text extracted from {file_name}. "
                "It may be a scanned/image-based PDF — OCR not supported in this version."
            )

        parsed = ParsedResume(
            file_name=file_name,
            file_path=str(path),
            raw_text=raw_text,
            page_count=page_count,
            char_count=len(raw_text),
            word_count=len(raw_text.split()),
            pages=pages_text,
        )

        logger.info(parsed.summary())
        return parsed

    except Exception as e:
        logger.error(f"❌ Failed to parse {file_name}: {e}")
        return ParsedResume(
            file_name=file_name,
            file_path=str(path),
            raw_text="",
            page_count=0,
            char_count=0,
            word_count=0,
            error=str(e),
        )


def clean_text(text: str) -> str:
    """
    Light cleanup of raw PDF text:
    - Normalize unicode whitespace and line endings
    - Collapse excessive blank lines (3+ → 2)
    - Strip leading/trailing whitespace per line

    NOT doing aggressive cleaning here — engine.py owns deeper normalization.
    """
    if not text:
        return ""

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Strip trailing whitespace from each line
    lines = [line.rstrip() for line in text.split("\n")]

    # Collapse 3+ consecutive blank lines into 2
    cleaned_lines = []
    blank_streak = 0
    for line in lines:
        if line.strip() == "":
            blank_streak += 1
            if blank_streak <= 2:
                cleaned_lines.append(line)
        else:
            blank_streak = 0
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


# ── Batch processing ──────────────────────────────────────────────────────────
def parse_resume_folder(folder_path: str) -> list[ParsedResume]:
    """
    Parse all PDF files in a folder (non-recursive).

    Args:
        folder_path: Path to the directory containing PDF resumes.

    Returns:
        List of ParsedResume objects (one per PDF found).
        Returns empty list if folder doesn't exist or contains no PDFs.
    """
    folder = Path(folder_path).resolve()

    if not folder.exists():
        logger.error(f"Folder not found: {folder_path}")
        return []

    pdf_files = sorted(folder.glob("*.pdf"))

    if not pdf_files:
        logger.warning(f"No PDF files found in: {folder_path}")
        return []

    logger.info(f"📂 Found {len(pdf_files)} PDF(s) in '{folder.name}/' — parsing...")

    results = []
    for pdf_path in pdf_files:
        parsed = extract_text_from_pdf(str(pdf_path))
        results.append(parsed)

    # Summary stats
    valid = sum(1 for r in results if r.is_valid)
    failed = len(results) - valid
    logger.info(
        f"✅ Parsed {valid}/{len(results)} resumes successfully."
        + (f" | ⚠️  {failed} failed/empty." if failed else "")
    )

    return results


def parse_uploaded_files(uploaded_files: list) -> list[ParsedResume]:
    """
    Parse a list of Streamlit UploadedFile objects directly from memory.
    No disk write needed — reads bytes in-memory via pypdf.

    Args:
        uploaded_files: List of st.UploadedFile objects from st.file_uploader().

    Returns:
        List of ParsedResume objects.
    """
    import io
    results = []

    for uf in uploaded_files:
        file_name = uf.name
        try:
            pdf_bytes = uf.read()
            reader = PdfReader(io.BytesIO(pdf_bytes))
            page_count = len(reader.pages)
            pages_text = []

            for i, page in enumerate(reader.pages):
                try:
                    page_text = page.extract_text() or ""
                    pages_text.append(clean_text(page_text))
                except Exception as page_err:
                    logger.warning(f"  ↳ Page {i+1} of {file_name} unreadable: {page_err}")
                    pages_text.append("")

            raw_text = "\n\n".join(pages_text).strip()

            parsed = ParsedResume(
                file_name=file_name,
                file_path=f"[uploaded]/{file_name}",
                raw_text=raw_text,
                page_count=page_count,
                char_count=len(raw_text),
                word_count=len(raw_text.split()),
                pages=pages_text,
            )

            logger.info(parsed.summary())
            results.append(parsed)

        except Exception as e:
            logger.error(f"❌ Failed to parse uploaded file {file_name}: {e}")
            results.append(ParsedResume(
                file_name=file_name,
                file_path=f"[uploaded]/{file_name}",
                raw_text="",
                page_count=0,
                char_count=0,
                word_count=0,
                error=str(e),
            ))

    return results


# ── Quick test / standalone run ───────────────────────────────────────────────
if __name__ == "__main__":
    """
    Quick smoke test — drop a PDF next to this file and run:
        python src/parser.py
    """
    import sys

    test_path = sys.argv[1] if len(sys.argv) > 1 else "data/"

    if test_path.endswith(".pdf"):
        result = extract_text_from_pdf(test_path)
        print("\n── Extracted Text Preview (first 500 chars) ──")
        print(result.raw_text[:500] or "[empty]")
    else:
        results = parse_resume_folder(test_path)
        for r in results:
            print(r.summary())
            if r.error:
                print(f"   Error: {r.error}")