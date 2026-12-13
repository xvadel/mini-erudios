"""Deterministic extraction, validation, and safe storage for uploaded research files."""

from __future__ import annotations

import hashlib
import io
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from erudios.corpus.schema import sha1
from erudios.db import repo

REPO_ROOT = Path(__file__).resolve().parents[4]
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB hard cap
MAX_DOCX_UNCOMPRESSED_BYTES = 25 * 1024 * 1024
SUPPORTED_EXTENSIONS = frozenset({".pdf", ".docx", ".md"})
MIN_EXTRACTED_CHARS = 20
MIN_EXTRACTED_WORDS = 5

_W_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_BINARY_PREFIXES = (
    b"%PDF-",
    b"PK\x03\x04",
    b"PK\x05\x06",
    b"PK\x07\x08",
    b"\x7fELF",
    b"MZ",
    b"\x89PNG\r\n\x1a\n",
    b"\xff\xd8\xff",
)
_GENERIC_MIME_TYPES = {"", "application/octet-stream", "binary/octet-stream"}
_ALLOWED_MIMES: dict[str, set[str]] = {
    ".pdf": {"application/pdf", "application/x-pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/zip",
    },
    ".md": {"text/markdown", "text/x-markdown", "text/plain"},
}


class ResearchFileError(ValueError):
    """Base validation/extraction error for uploaded research files."""

    status_code: int = 400


class UnsupportedResearchFileError(ResearchFileError):
    """Raised for unsupported extensions or mismatched file signatures."""

    status_code: int = 415


class FileTooLargeError(ResearchFileError):
    """Raised when an uploaded file exceeds MAX_UPLOAD_BYTES."""

    status_code: int = 413


@dataclass(frozen=True)
class ExtractedResearchDocument:
    """Normalized extraction output for PDF, DOCX, or Markdown."""

    title: str
    text: str
    word_count: int
    file_ext: str
    page_count: int | None
    content_hash: str
    file_size_bytes: int


@dataclass(frozen=True)
class ResearchIngestResult:
    """Result of persisting an uploaded research document into the Library."""

    doc_id: str
    upload_id: int
    title: str
    file_ext: str
    file_size_bytes: int
    content_hash: str
    page_count: int | None
    word_count: int
    storage_path: str
    status: str
    duplicate: bool


def resolve_upload_dir() -> Path:
    """Return isolated upload storage directory (never inside data/corpus)."""
    explicit = os.getenv("UPLOAD_DIR", "").strip()
    if explicit:
        return Path(explicit)
    db_env = os.getenv("DB_PATH", "").strip()
    if db_env:
        return Path(db_env).resolve().parent / "uploads"
    return REPO_ROOT / "data" / "uploads"


async def read_upload_bytes(upload_file: Any, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Stream an UploadFile in 64 KiB chunks, enforcing max_bytes before full buffering."""
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload_file.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise FileTooLargeError(
                f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _normalize_extension(filename: str) -> str:
    ext = Path(filename.strip()).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedResearchFileError(
            f"Unsupported file type {ext or '(none)'!r}. Allowed types: .pdf, .docx, .md."
        )
    return ext


def _validate_signature_and_mime(
    ext: str,
    raw_bytes: bytes,
    content_type: str | None = None,
) -> None:
    if not raw_bytes:
        raise ResearchFileError("Uploaded file is empty.")

    mime = (content_type or "").split(";")[0].strip().lower()
    if mime and mime not in _GENERIC_MIME_TYPES and mime not in _ALLOWED_MIMES[ext]:
        raise UnsupportedResearchFileError(
            f"MIME type {mime!r} does not match expected {ext} format."
        )

    if ext == ".pdf":
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise UnsupportedResearchFileError("File signature is not a valid PDF (%PDF-).")
    elif ext == ".docx":
        if not raw_bytes.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            raise UnsupportedResearchFileError("File signature is not a valid DOCX ZIP archive.")
    elif ext == ".md":
        if any(raw_bytes.startswith(sig) for sig in _BINARY_PREFIXES) or b"\x00" in raw_bytes:
            raise UnsupportedResearchFileError("Binary content is not allowed for Markdown (.md) files.")


def _clean_block_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    joined = "\n".join(lines)
    return re.sub(r"\n{3,}", "\n\n", joined).strip()


def _fallback_title(filename: str) -> str:
    stem = Path(filename.strip()).stem
    cleaned = re.sub(r"[_\-]+", " ", stem).strip()
    return (cleaned[:200] if cleaned else "Uploaded Research Document")


def _extract_pdf(raw_bytes: bytes) -> tuple[str, str | None, int]:
    try:
        reader = PdfReader(io.BytesIO(raw_bytes), strict=False)
    except Exception as exc:
        raise ResearchFileError(f"Corrupt or unreadable PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ResearchFileError("Encrypted PDFs are not supported. Please upload an unencrypted PDF.")

    try:
        num_pages = len(reader.pages)
        pages_text: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            raw_page = page.extract_text() or ""
            cleaned = _clean_block_whitespace(raw_page)
            if cleaned:
                pages_text.append(f"[Page {idx}]\n{cleaned}")
    except Exception as exc:
        raise ResearchFileError(f"Failed to read pages from PDF: {exc}") from exc

    title: str | None = None
    try:
        meta = reader.metadata
        if meta and getattr(meta, "title", None):
            t = str(meta.title).strip()
            if t:
                title = t[:240]
    except Exception:
        title = None

    return "\n\n".join(pages_text), title, num_pages


def _extract_docx(raw_bytes: bytes) -> tuple[str, str | None, None]:
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise ResearchFileError("Malformed DOCX archive: missing word/document.xml.")
            total_uncompressed = sum(info.file_size for info in zf.infolist())
            if total_uncompressed > MAX_DOCX_UNCOMPRESSED_BYTES:
                raise ResearchFileError("DOCX uncompressed content exceeds safety limit.")
            xml_bytes = zf.read("word/document.xml")
    except ResearchFileError:
        raise
    except zipfile.BadZipFile as exc:
        raise ResearchFileError("Malformed or corrupt DOCX ZIP archive.") from exc
    except Exception as exc:
        raise ResearchFileError(f"Failed to read DOCX archive: {exc}") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise ResearchFileError("Malformed XML inside DOCX document.") from exc

    paragraphs: list[str] = []
    first_heading: str | None = None

    for p_el in root.iter(f"{_W_NS}p"):
        parts: list[str] = []
        for child in p_el.iter():
            tag = child.tag
            if tag == f"{_W_NS}t" and child.text:
                parts.append(child.text)
            elif tag == f"{_W_NS}tab":
                parts.append(" ")
            elif tag in (f"{_W_NS}br", f"{_W_NS}cr"):
                parts.append("\n")
        para_text = re.sub(r"[ \t]+", " ", "".join(parts)).strip()
        if not para_text:
            continue

        style_val = ""
        p_pr = p_el.find(f"{_W_NS}pPr")
        if p_pr is not None:
            p_style = p_pr.find(f"{_W_NS}pStyle")
            if p_style is not None:
                style_val = str(p_style.attrib.get(f"{_W_NS}val", "")).lower()

        if style_val.startswith("heading"):
            level_match = re.search(r"(\d+)", style_val)
            level = min(4, max(1, int(level_match.group(1)) if level_match else 1))
            if first_heading is None:
                first_heading = para_text[:240]
            paragraphs.append(f"{'#' * level} {para_text}")
        else:
            if style_val == "title" and first_heading is None:
                first_heading = para_text[:240]
            paragraphs.append(para_text)

    return "\n\n".join(paragraphs), first_heading, None


def _extract_markdown(raw_bytes: bytes) -> tuple[str, str | None, None]:
    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ResearchFileError("Markdown file must be valid UTF-8 text.") from exc

    cleaned = _clean_block_whitespace(decoded)
    title: str | None = None
    for line in cleaned.splitlines():
        m = re.match(r"^\s*#\s+(.+)$", line)
        if m:
            title = m.group(1).strip()[:240]
            break
    return cleaned, title, None


def extract_research_bytes(
    *,
    filename: str,
    raw_bytes: bytes,
    content_type: str | None = None,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> ExtractedResearchDocument:
    """Validate and deterministically extract text from PDF, DOCX, or Markdown bytes."""
    if len(raw_bytes) > max_bytes:
        raise FileTooLargeError(
            f"Uploaded file exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MiB."
        )

    ext = _normalize_extension(filename)
    _validate_signature_and_mime(ext, raw_bytes, content_type=content_type)

    if ext == ".pdf":
        text, extracted_title, page_count = _extract_pdf(raw_bytes)
    elif ext == ".docx":
        text, extracted_title, page_count = _extract_docx(raw_bytes)
    else:
        text, extracted_title, page_count = _extract_markdown(raw_bytes)

    word_count = len(text.split())
    if len(text.strip()) < MIN_EXTRACTED_CHARS or word_count < MIN_EXTRACTED_WORDS:
        raise ResearchFileError(
            "No usable text could be extracted from the uploaded file."
        )

    title = extracted_title or _fallback_title(filename)
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    return ExtractedResearchDocument(
        title=title,
        text=text,
        word_count=word_count,
        file_ext=ext,
        page_count=page_count,
        content_hash=content_hash,
        file_size_bytes=len(raw_bytes),
    )


def ingest_research_upload(
    *,
    user_id: int,
    filename: str,
    raw_bytes: bytes,
    content_type: str | None = None,
    upload_dir: Path | None = None,
    now_iso: str | None = None,
) -> ResearchIngestResult:
    """Extract, safely store on disk, and persist an uploaded research document in SQLite."""
    extracted = extract_research_bytes(
        filename=filename,
        raw_bytes=raw_bytes,
        content_type=content_type,
    )

    existing = repo.get_research_upload_by_hash(user_id, extracted.content_hash)
    if existing is not None:
        doc_row = repo.get_doc(str(existing["doc_id"]))
        return ResearchIngestResult(
            doc_id=str(existing["doc_id"]),
            upload_id=int(existing["id"]),
            title=str(doc_row["title"]) if doc_row and doc_row["title"] else extracted.title,
            file_ext=str(existing["file_ext"]),
            file_size_bytes=int(existing["file_size_bytes"]),
            content_hash=str(existing["content_hash"]),
            page_count=existing["page_count"],
            word_count=int(doc_row["word_count"]) if doc_row else extracted.word_count,
            storage_path=str(existing["storage_path"]),
            status=str(existing["status"]),
            duplicate=True,
        )

    base_dir = (upload_dir or resolve_upload_dir()).resolve()
    user_dir = (base_dir / f"user_{user_id}").resolve()
    if not user_dir.is_relative_to(base_dir):
        raise ResearchFileError("Invalid upload storage directory.")
    user_dir.mkdir(parents=True, exist_ok=True)

    target_path = (user_dir / f"{extracted.content_hash}{extracted.file_ext}").resolve()
    if not target_path.is_relative_to(user_dir):
        raise ResearchFileError("Invalid upload target path.")
    target_path.write_bytes(raw_bytes)

    doc_id = sha1(f"upload:{user_id}:{extracted.content_hash}")
    ts = now_iso or datetime.now(UTC).isoformat()
    safe_original_name = Path(filename.strip()).name[:240] or f"upload{extracted.file_ext}"

    repo.upsert_doc(
        {
            "id": doc_id,
            "url": f"upload://{user_id}/{extracted.content_hash[:16]}",
            "title": extracted.title,
            "source": "Uploaded Research",
            "type": "article",
            "language": "en",
            "published_at": ts,
            "fetched_at": ts,
            "word_count": extracted.word_count,
            "topics": [],
            "text": extracted.text,
        }
    )

    upload_id = repo.create_research_upload(
        user_id=user_id,
        doc_id=doc_id,
        original_name=safe_original_name,
        file_ext=extracted.file_ext,
        file_size_bytes=extracted.file_size_bytes,
        content_hash=extracted.content_hash,
        storage_path=str(target_path),
        page_count=extracted.page_count,
        status="extracted",
        created_at=ts,
    )

    return ResearchIngestResult(
        doc_id=doc_id,
        upload_id=upload_id,
        title=extracted.title,
        file_ext=extracted.file_ext,
        file_size_bytes=extracted.file_size_bytes,
        content_hash=extracted.content_hash,
        page_count=extracted.page_count,
        word_count=extracted.word_count,
        storage_path=str(target_path),
        status="extracted",
        duplicate=False,
    )
