"""PDF validation, text extraction, and local file-storage helpers."""

import hashlib
import uuid
from io import BytesIO
from pathlib import Path
from typing import Optional

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PdfUploadError(ValueError):
    """Raised when a selected file is not a readable, text-based PDF."""


def validate_pdf_file(file_name: str, file_bytes: bytes) -> None:
    """Reject empty files, non-PDF names, and files without a PDF header."""
    if not file_bytes:
        raise PdfUploadError("The selected file is empty.")

    if not file_name.lower().endswith(".pdf"):
        raise PdfUploadError("Please choose a file with the .pdf extension.")

    # A real PDF normally starts with this signature near the beginning.
    if b"%PDF-" not in file_bytes[:1024]:
        raise PdfUploadError("This file does not appear to be a valid PDF.")


def extract_pdf_text(file_name: str, file_bytes: bytes) -> tuple[str, int]:
    """Return all extractable page text and the number of pages in a PDF."""
    validate_pdf_file(file_name, file_bytes)

    try:
        reader = PdfReader(BytesIO(file_bytes), strict=False)

        if reader.is_encrypted:
            try:
                password_result = reader.decrypt("")
            except PdfReadError as error:
                raise PdfUploadError(
                    "This PDF is password-protected and cannot be opened."
                ) from error

            if not password_result:
                raise PdfUploadError(
                    "This PDF is password-protected and cannot be opened."
                )

        page_count = len(reader.pages)
        if page_count == 0:
            raise PdfUploadError("This PDF has no pages.")

        page_text = []
        for page in reader.pages:
            text = page.extract_text()
            if text and text.strip():
                page_text.append(text.strip())

    except PdfUploadError:
        raise
    except (PdfReadError, OSError, UnicodeDecodeError) as error:
        raise PdfUploadError(
            "PyPDF could not read this file. It may be damaged or unsupported."
        ) from error

    extracted_text = "\n\n".join(page_text)
    if not extracted_text:
        raise PdfUploadError(
            "No selectable text was found. The PDF may be blank or contain "
            "only scanned images."
        )

    return extracted_text, page_count


def save_pdf(
    file_name: str,
    file_bytes: bytes,
    upload_directory: Optional[Path] = None,
) -> Path:
    """Save a validated PDF in uploads/ using a unique, safe filename."""
    validate_pdf_file(file_name, file_bytes)

    if upload_directory is None:
        upload_directory = Path(__file__).resolve().parents[1] / "uploads"

    original_name = Path(file_name.replace("\\", "/")).name
    invalid_name_characters = '<>:"/\\|?*'
    safe_name = "".join(
        "_" if character in invalid_name_characters or ord(character) < 32 else character
        for character in original_name
    ).strip(" .")
    if not safe_name:
        safe_name = "study_notes.pdf"

    upload_directory.mkdir(parents=True, exist_ok=True)
    stored_path = upload_directory / f"{uuid.uuid4().hex}_{safe_name}"

    # Exclusive creation prevents accidentally overwriting an existing upload.
    with stored_path.open("xb") as saved_file:
        saved_file.write(file_bytes)

    return stored_path


def get_pdf_sha256(file_bytes: bytes) -> str:
    """Return a content fingerprint used to avoid duplicate session entries."""
    return hashlib.sha256(file_bytes).hexdigest()
