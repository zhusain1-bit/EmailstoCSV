"""
PDF extractor: converts a 10-K or proxy PDF to cleaned financial statement text sections.

Strategy:
  1. Use pdfplumber (table-geometry aware) for primary extraction.
  2. Fall back to pypdf2 for simple text extraction if pdfplumber fails.
  3. Isolate the three financial statement sections using sentinel phrases.
  4. Pre-clean the text before handing it to Claude (strip superscripts, etc.).

This keeps Claude's input tokens minimal (~90% reduction vs. full document).
"""

import logging
import re
from typing import Optional

from models import ExtractionError
from utils import clean_number_text

logger = logging.getLogger(__name__)

# ── Section sentinel phrases ──────────────────────────────────────────────────
# Matched case-insensitively. First match per section wins.

FINANCIAL_SECTION_MARKERS: dict[str, list[str]] = {
    "income_statement": [
        "consolidated statements of operations",
        "consolidated statements of income",
        "consolidated statements of earnings",
        "consolidated statement of operations",
        "consolidated statement of income",
        "statements of comprehensive income",
        "statements of operations and comprehensive",
        "consolidated statements of comprehensive income",
    ],
    "balance_sheet": [
        "consolidated balance sheets",
        "consolidated balance sheet",
        "consolidated statements of financial position",
        "consolidated statements of financial condition",
        "consolidated statement of financial position",
        "balance sheets",
    ],
    "cash_flow": [
        "consolidated statements of cash flows",
        "consolidated statements of cash flow",
        "consolidated statement of cash flows",
        "statements of cash flows",
    ],
}

# Cover-page patterns for company name and fiscal year
_COMPANY_NAME_PATTERNS = [
    r"(?:annual report on form 10-k\s+(?:for\s+)?(?:the\s+)?(?:fiscal\s+)?year\s+ended[^\n]*\n\s*)([A-Z][A-Za-z0-9,\.\s&\-']+(?:Inc\.|Corp\.|LLC|Ltd\.|L\.P\.|plc|N\.V\.)?)",
    r"^([A-Z][A-Za-z0-9,\.\s&\-']{5,60}(?:Inc\.|Corp\.|LLC|Ltd\.|L\.P\.|plc|N\.V\.))",
]

_FISCAL_YEAR_PATTERNS = [
    r"(?:for the (?:fiscal )?year ended|year ended)\s+((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4})",
    r"(?:fiscal year ended|year ended)\s+(\d{1,2}/\d{1,2}/\d{4})",
    r"(?:fiscal year ended|year ended)\s+(\w+ \d{1,2}, \d{4})",
]

# SIC code pattern
_SIC_PATTERN = r"SIC\s+(?:Code\s+)?[:#]?\s*(\d{4})"

# How many pages to extract per section (after the section header)
MAX_PAGES_PER_SECTION = 6


# ── Public API ────────────────────────────────────────────────────────────────

def extract_financial_sections(
    pdf_bytes: bytes,
    max_pages_per_section: int = MAX_PAGES_PER_SECTION,
) -> dict[str, str]:
    """
    Extract and return financial statement text sections from a PDF.

    Returns:
        dict with keys:
          - "income_statement"   : cleaned IS text
          - "balance_sheet"      : cleaned BS text
          - "cash_flow"          : cleaned CF text
          - "company_name"       : best-guess company name (may be empty)
          - "fiscal_year_end"    : best-guess FY end date string (may be empty)
          - "sic_code"           : SIC code if found on cover page (may be empty)
          - "full_text_preview"  : first 3 pages of text (for debugging)

    Raises:
        ExtractionError: if no financial sections are found (e.g., scanned PDF).
    """
    pages = _extract_pages(pdf_bytes)

    if not pages:
        raise ExtractionError(
            "Could not extract text from PDF. "
            "If this is a scanned document, please use an OCR tool first "
            "(e.g., Adobe Acrobat, PDF24, or Smallpdf) and re-upload."
        )

    full_text = "\n".join(pages)

    # Metadata from cover pages
    cover_text = "\n".join(pages[:5])
    company_name = _extract_company_name(cover_text)
    fiscal_year_end = _extract_fiscal_year_end(cover_text)
    sic_code = _extract_sic_code(cover_text + "\n".join(pages[:10]))

    # Locate each financial section
    sections: dict[str, str] = {}
    section_order = list(FINANCIAL_SECTION_MARKERS.keys())

    for section_key in section_order:
        text = _find_section(pages, section_key, max_pages_per_section)
        if text:
            sections[section_key] = _clean_section_text(text)
            logger.debug("Extracted section '%s' (%d chars)", section_key, len(text))
        else:
            logger.warning("Section '%s' not found in PDF", section_key)
            sections[section_key] = ""

    found_sections = [k for k, v in sections.items() if v]
    if not found_sections:
        raise ExtractionError(
            "No financial statement sections found in this PDF. "
            "Ensure the file is a 10-K or annual report with audited financial statements. "
            "If the PDF is scanned/image-based, run OCR first."
        )

    return {
        "income_statement": sections.get("income_statement", ""),
        "balance_sheet": sections.get("balance_sheet", ""),
        "cash_flow": sections.get("cash_flow", ""),
        "company_name": company_name,
        "fiscal_year_end": fiscal_year_end,
        "sic_code": sic_code,
        "full_text_preview": "\n".join(pages[:3]),
    }


# ── Internal helpers ──────────────────────────────────────────────────────────

def _extract_pages(pdf_bytes: bytes) -> list[str]:
    """
    Extract text from each PDF page. Tries pdfplumber first, pypdf2 as fallback.
    Returns a list of strings, one per page.
    """
    pages = _extract_with_pdfplumber(pdf_bytes)
    if not pages or sum(len(p) for p in pages) < 500:
        logger.info("pdfplumber returned little text; trying pypdf2 fallback")
        pages = _extract_with_pypdf2(pdf_bytes)
    return pages


def _extract_with_pdfplumber(pdf_bytes: bytes) -> list[str]:
    """Extract text using pdfplumber with table-geometry awareness."""
    try:
        import pdfplumber
        import io

        page_texts: list[str] = []
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for page in pdf.pages:
                # Extract tables first (preserves column alignment)
                text_parts: list[str] = []
                try:
                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            for row in table:
                                cleaned_row = [
                                    (cell or "").strip() for cell in row
                                ]
                                text_parts.append("\t".join(cleaned_row))
                    else:
                        raw = page.extract_text(x_tolerance=3, y_tolerance=3)
                        if raw:
                            text_parts.append(raw)
                except Exception:
                    raw = page.extract_text()
                    if raw:
                        text_parts.append(raw)

                page_texts.append("\n".join(text_parts))

        return page_texts
    except ImportError:
        logger.warning("pdfplumber not installed; skipping")
        return []
    except Exception as e:
        logger.warning("pdfplumber extraction failed: %s", e)
        return []


def _extract_with_pypdf2(pdf_bytes: bytes) -> list[str]:
    """Fallback: extract text using pypdf2."""
    try:
        import io

        try:
            from pypdf import PdfReader  # pypdf (newer package name)
        except ImportError:
            from PyPDF2 import PdfReader  # PyPDF2 (older package name)

        reader = PdfReader(io.BytesIO(pdf_bytes))
        return [
            (page.extract_text() or "") for page in reader.pages
        ]
    except ImportError:
        logger.warning("Neither pypdf nor PyPDF2 installed")
        return []
    except Exception as e:
        logger.warning("pypdf2 extraction failed: %s", e)
        return []


def _find_section(
    pages: list[str],
    section_key: str,
    max_pages: int,
) -> str:
    """
    Scan pages for a financial section header and return
    the text of the section (header page + up to max_pages following pages).
    """
    markers = FINANCIAL_SECTION_MARKERS[section_key]

    for page_idx, page_text in enumerate(pages):
        lower_page = page_text.lower()
        for marker in markers:
            if marker in lower_page:
                # Collect this page and the following max_pages-1 pages
                end_idx = min(page_idx + max_pages, len(pages))
                section_pages = pages[page_idx:end_idx]
                return "\n".join(section_pages)

    return ""


def _clean_section_text(text: str) -> str:
    """
    Clean extracted section text before sending to Claude.
    - Apply number pre-cleaning (footnote superscripts, parenthetical negatives)
    - Remove excessive whitespace
    - Truncate to a reasonable token budget (~8000 chars ≈ ~2000 tokens)
    """
    text = clean_number_text(text)

    # Collapse runs of spaces (but keep newlines for structure)
    text = re.sub(r"[ \t]{3,}", "  ", text)
    # Collapse runs of blank lines
    text = re.sub(r"\n{4,}", "\n\n\n", text)

    # Hard truncation to avoid hitting Claude context limits
    MAX_CHARS = 12_000
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS] + "\n[... truncated for length ...]"

    return text.strip()


def _extract_company_name(cover_text: str) -> str:
    """Best-effort extraction of company name from cover page text."""
    for pattern in _COMPANY_NAME_PATTERNS:
        match = re.search(pattern, cover_text, re.MULTILINE | re.IGNORECASE)
        if match:
            name = match.group(1).strip().rstrip(",.")
            if 3 < len(name) < 100:
                return name
    return ""


def _extract_fiscal_year_end(cover_text: str) -> str:
    """Best-effort extraction of fiscal year end date from cover page text."""
    for pattern in _FISCAL_YEAR_PATTERNS:
        match = re.search(pattern, cover_text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ""


def _extract_sic_code(text: str) -> str:
    """Extract SIC code if present in document text."""
    match = re.search(_SIC_PATTERN, text, re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return ""
