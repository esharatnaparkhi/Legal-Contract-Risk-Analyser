"""
Document parsing utilities for the Legal Contract Risk Analyzer.
Supports PDF (via PyMuPDF) and DOCX (via python-docx) formats.
"""

import re
import unicodedata
import logging
from typing import Optional, Tuple
from io import BytesIO

logger = logging.getLogger(__name__)


def parse_pdf(file_bytes: bytes) -> str:
    """
    Parse a PDF file and extract text content.

    Args:
        file_bytes: Raw bytes of the PDF file

    Returns:
        Extracted text content as a string

    Raises:
        ValueError: If the PDF cannot be parsed
        ImportError: If PyMuPDF is not installed
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as e:
        raise ImportError(
            "PyMuPDF (fitz) is required for PDF parsing. "
            "Install it with: pip install pymupdf"
        ) from e

    try:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        pages_text = []

        for page_num in range(len(doc)):
            page = doc.load_page(page_num)

            # Extract text with layout preservation
            text = page.get_text("text", sort=True)

            if text.strip():
                # Add page marker for tracking
                pages_text.append(f"[PAGE {page_num + 1}]\n{text}")

        doc.close()

        if not pages_text:
            raise ValueError("No text content extracted from PDF. The file may be image-based or encrypted.")

        full_text = "\n\n".join(pages_text)
        logger.info(f"PDF parsed successfully: {len(pages_text)} pages, {len(full_text)} characters")
        return full_text

    except Exception as e:
        logger.error(f"PDF parsing error: {str(e)}")
        raise ValueError(f"Failed to parse PDF: {str(e)}") from e


def parse_docx(file_bytes: bytes) -> str:
    """
    Parse a DOCX file and extract text content.

    Args:
        file_bytes: Raw bytes of the DOCX file

    Returns:
        Extracted text content as a string

    Raises:
        ValueError: If the DOCX cannot be parsed
        ImportError: If python-docx is not installed
    """
    try:
        from docx import Document
    except ImportError as e:
        raise ImportError(
            "python-docx is required for DOCX parsing. "
            "Install it with: pip install python-docx"
        ) from e

    try:
        doc = Document(BytesIO(file_bytes))
        content_parts = []
        current_section = None

        for element in doc.element.body:
            tag = element.tag.split("}")[-1] if "}" in element.tag else element.tag

            if tag == "p":
                # Process paragraph
                para_text = ""
                style_name = ""

                # Get paragraph style
                if hasattr(element, "pPr") and element.pPr is not None:
                    pStyle = element.pPr.find(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}pStyle"
                    )
                    if pStyle is not None:
                        style_name = pStyle.get(
                            "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val",
                            ""
                        )

                # Extract text from runs
                for child in element.iter():
                    child_tag = child.tag.split("}")[-1] if "}" in child.tag else child.tag
                    if child_tag == "t" and child.text:
                        para_text += child.text
                    elif child_tag == "br":
                        para_text += "\n"

                if para_text.strip():
                    # Detect section headings
                    if style_name.startswith("Heading") or style_name.startswith("heading"):
                        current_section = para_text.strip()
                        content_parts.append(f"\n[SECTION: {current_section}]\n")
                    else:
                        if current_section:
                            content_parts.append(para_text.strip())
                        else:
                            content_parts.append(para_text.strip())

            elif tag == "tbl":
                # Process table
                table_text = _extract_table_text(element)
                if table_text:
                    content_parts.append(f"[TABLE]\n{table_text}\n[/TABLE]")

        # Also extract from standard paragraph API for robustness
        if not content_parts:
            for para in doc.paragraphs:
                if para.text.strip():
                    content_parts.append(para.text.strip())

        full_text = "\n".join(content_parts)

        if not full_text.strip():
            raise ValueError("No text content extracted from DOCX file.")

        logger.info(f"DOCX parsed successfully: {len(full_text)} characters")
        return full_text

    except Exception as e:
        logger.error(f"DOCX parsing error: {str(e)}")
        raise ValueError(f"Failed to parse DOCX: {str(e)}") from e


def _extract_table_text(table_element) -> str:
    """Extract text from a DOCX table XML element."""
    rows = []
    for row in table_element.iter():
        row_tag = row.tag.split("}")[-1] if "}" in row.tag else row.tag
        if row_tag == "tr":
            cells = []
            for cell in row.iter():
                cell_tag = cell.tag.split("}")[-1] if "}" in cell.tag else cell.tag
                if cell_tag == "tc":
                    cell_text = ""
                    for t in cell.iter():
                        t_tag = t.tag.split("}")[-1] if "}" in t.tag else t.tag
                        if t_tag == "t" and t.text:
                            cell_text += t.text
                    cells.append(cell_text.strip())
            if cells:
                rows.append(" | ".join(cells))
    return "\n".join(rows)


def parse_document(filename: str, file_bytes: bytes) -> str:
    """
    Parse a document based on its file extension.

    Args:
        filename: Original filename including extension
        file_bytes: Raw bytes of the document

    Returns:
        Extracted and cleaned text content

    Raises:
        ValueError: If the file type is not supported or parsing fails
    """
    filename_lower = filename.lower()

    if filename_lower.endswith(".pdf"):
        raw_text = parse_pdf(file_bytes)
    elif filename_lower.endswith(".docx"):
        raw_text = parse_docx(file_bytes)
    elif filename_lower.endswith(".doc"):
        raise ValueError(
            "Legacy .doc format is not supported. "
            "Please convert to .docx format and re-upload."
        )
    elif filename_lower.endswith(".txt"):
        raw_text = file_bytes.decode("utf-8", errors="replace")
    else:
        extension = filename.rsplit(".", 1)[-1] if "." in filename else "unknown"
        raise ValueError(
            f"Unsupported file format: .{extension}. "
            "Supported formats: PDF, DOCX, TXT"
        )

    return clean_text(raw_text)


def clean_text(text: str) -> str:
    """
    Clean and normalize extracted text.

    Operations performed:
    - Unicode normalization (NFKC)
    - Remove null bytes and control characters
    - Fix common OCR/encoding artifacts
    - Normalize whitespace (preserve paragraph breaks)
    - Remove excessive blank lines

    Args:
        text: Raw extracted text

    Returns:
        Cleaned and normalized text
    """
    if not text:
        return ""

    # Unicode normalization
    text = unicodedata.normalize("NFKC", text)

    # Remove null bytes and non-printable control characters
    # but preserve tabs, newlines, and carriage returns
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Fix common ligatures and special characters
    ligature_map = {
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2014": " - ",
        "\u2013": "-",
        "\u00a0": " ",  # non-breaking space
        "\u200b": "",   # zero-width space
        "\ufffd": "",   # replacement character
    }
    for char, replacement in ligature_map.items():
        text = text.replace(char, replacement)

    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Fix hyphenated words broken across lines (common in PDFs)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # Remove excessive spaces within lines (but not leading spaces for indentation)
    lines = text.split("\n")
    cleaned_lines = []
    for line in lines:
        # Normalize multiple spaces to single space within a line
        line = re.sub(r" {2,}", " ", line)
        # Strip trailing whitespace
        line = line.rstrip()
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)

    # Collapse more than 3 consecutive newlines into 2 (preserve paragraph breaks)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Remove lines that are just whitespace or single characters
    lines = text.split("\n")
    meaningful_lines = []
    for line in lines:
        stripped = line.strip()
        # Keep empty lines (paragraph separators) and lines with actual content
        if not stripped or len(stripped) > 1:
            meaningful_lines.append(line)

    text = "\n".join(meaningful_lines)

    # Final strip
    text = text.strip()

    return text


def extract_sections(text: str) -> dict:
    """
    Extract document sections from parsed text.

    Attempts to identify section headings and map content to sections.

    Args:
        text: Cleaned document text

    Returns:
        Dictionary mapping section names to their text content
    """
    sections = {}
    current_section = "PREAMBLE"
    current_content = []

    # Common legal document section patterns
    section_patterns = [
        r"^\s*(?:SECTION|ARTICLE|CLAUSE)\s+\d+[\.\:]\s*(.+)$",
        r"^\s*\d+[\.\)]\s+([A-Z][A-Z\s]{3,})$",
        r"^\[SECTION:\s*(.+?)\]$",
        r"^([A-Z][A-Z\s]{3,})\s*$",
    ]

    compiled_patterns = [re.compile(p, re.MULTILINE | re.IGNORECASE) for p in section_patterns]

    lines = text.split("\n")
    for line in lines:
        is_section_header = False
        for pattern in compiled_patterns:
            match = pattern.match(line.strip())
            if match:
                # Save current section
                if current_content:
                    sections[current_section] = "\n".join(current_content).strip()
                current_section = match.group(1).strip().upper()
                current_content = []
                is_section_header = True
                break

        if not is_section_header:
            current_content.append(line)

    # Save last section
    if current_content:
        sections[current_section] = "\n".join(current_content).strip()

    return sections


def get_page_number(text: str, position: int) -> Optional[int]:
    """
    Determine the page number for a given character position in the text.

    Args:
        text: Full document text with [PAGE N] markers
        position: Character position in the text

    Returns:
        Page number (1-indexed) or None if not determinable
    """
    page_markers = list(re.finditer(r"\[PAGE (\d+)\]", text))

    if not page_markers:
        return None

    current_page = 1
    for marker in page_markers:
        if marker.start() > position:
            break
        current_page = int(marker.group(1))

    return current_page


def truncate_text(text: str, max_chars: int = 50000) -> Tuple[str, bool]:
    """
    Truncate text to a maximum character limit.

    Args:
        text: Input text
        max_chars: Maximum number of characters

    Returns:
        Tuple of (truncated text, was_truncated boolean)
    """
    if len(text) <= max_chars:
        return text, False

    # Try to truncate at a paragraph boundary
    truncated = text[:max_chars]
    last_para = truncated.rfind("\n\n")
    if last_para > max_chars * 0.8:
        truncated = truncated[:last_para]

    return truncated, True
