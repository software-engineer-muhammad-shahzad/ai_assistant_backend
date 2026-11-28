"""Step 1 of ingestion: turn a file into plain text, page by page.

    from backend.features.documents.ingestion.extractors import extract
    pages = extract(r"C:\\docs\\policy.pdf")   # -> [(1, "text..."), (2, "text..."), ...]

Everything runs locally (no internet). Heavy libraries are imported only when
the matching file type is used.
"""
from __future__ import annotations

from pathlib import Path

from backend.core.config import settings

Page = tuple[int, str]  # (page_number starting at 1, text)

# A PDF page with fewer characters than this is treated as a scan and read with OCR.
MIN_TEXT_CHARS = 40
OCR_DPI = 300

SUPPORTED_EXTENSIONS = (
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv",
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".txt",
)


class ExtractionError(Exception):
    """The file could not be read."""


class UnsupportedFileType(ExtractionError):
    """The file extension is not one we can read."""


# --------------------------------------------------------------------- OCR

def _ocr_image(image) -> str:
    """Run Tesseract on a PIL image and return the text."""
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
    try:
        return pytesseract.image_to_string(image, lang=settings.ocr_langs)
    except pytesseract.TesseractNotFoundError as exc:
        raise ExtractionError(
            f"Tesseract OCR was not found at '{settings.tesseract_cmd}'. "
            "Install Tesseract or set TESSERACT_CMD in backend/.env."
        ) from exc
    except pytesseract.TesseractError as exc:
        raise ExtractionError(
            f"OCR failed (languages '{settings.ocr_langs}'): {exc}. "
            "Check that the language data is installed."
        ) from exc


# --------------------------------------------------------------------- PDF

def _extract_pdf(path: Path) -> list[Page]:
    import pymupdf
    from PIL import Image

    pages: list[Page] = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ExtractionError("The PDF is password protected.")
        for index, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if len(text) < MIN_TEXT_CHARS:
                # Scanned page: render at 300 dpi, then OCR.
                pix = page.get_pixmap(dpi=OCR_DPI, alpha=False)
                image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                text = _ocr_image(image).strip()
            if text:
                pages.append((index, text))
    return pages


# -------------------------------------------------------------------- DOCX

def _extract_docx(path: Path) -> list[Page]:
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    doc = Document(str(path))
    parts: list[str] = []

    # Walk the body in order so tables stay between the paragraphs they belong to.
    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            text = Paragraph(child, doc).text.strip()
            if text:
                parts.append(text)
        elif tag == "tbl":
            for row in Table(child, doc).rows:
                cells: list[str] = []
                seen: set[int] = set()
                for cell in row.cells:
                    if id(cell._tc) in seen:  # merged cells repeat
                        continue
                    seen.add(id(cell._tc))
                    value = " ".join(cell.text.split())
                    if value:
                        cells.append(value)
                if cells:
                    parts.append(" | ".join(cells))

    text = "\n".join(parts).strip()
    # Word files have no fixed pages, so the whole document is page 1.
    return [(1, text)] if text else []


# -------------------------------------------------------------------- PPTX

def _shape_texts(shapes) -> list[str]:
    out: list[str] = []
    for shape in shapes:
        if shape.shape_type == 6 and hasattr(shape, "shapes"):  # group
            out.extend(_shape_texts(shape.shapes))
            continue
        if getattr(shape, "has_table", False) and shape.has_table:
            for row in shape.table.rows:
                cells = [" ".join(c.text.split()) for c in row.cells]
                cells = [c for c in cells if c]
                if cells:
                    out.append(" | ".join(cells))
        elif getattr(shape, "has_text_frame", False) and shape.has_text_frame:
            text = shape.text_frame.text.strip()
            if text:
                out.append(text)
    return out


def _extract_pptx(path: Path) -> list[Page]:
    from pptx import Presentation

    pages: list[Page] = []
    for index, slide in enumerate(Presentation(str(path)).slides, start=1):
        parts = _shape_texts(slide.shapes)
        if slide.has_notes_slide:
            notes = slide.notes_slide.notes_text_frame
            if notes is not None and notes.text.strip():
                parts.append("Speaker notes: " + notes.text.strip())
        text = "\n".join(parts).strip()
        if text:
            pages.append((index, text))
    return pages


# ------------------------------------------------------------ XLSX and CSV

def _frame_to_text(frame) -> str:
    frame = frame.dropna(how="all").dropna(axis=1, how="all").fillna("")
    lines = []
    for row in frame.itertuples(index=False):
        cells = [str(v).strip() for v in row]
        if any(cells):
            lines.append(" | ".join(cells))
    return "\n".join(lines)


def _extract_xlsx(path: Path) -> list[Page]:
    import pandas as pd

    sheets = pd.read_excel(path, sheet_name=None, header=None, dtype=str, engine="openpyxl")
    pages: list[Page] = []
    for index, (name, frame) in enumerate(sheets.items(), start=1):
        body = _frame_to_text(frame)
        if body:
            pages.append((index, f"Sheet: {name}\n{body}"))
    return pages


def _extract_csv(path: Path) -> list[Page]:
    import pandas as pd

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            frame = pd.read_csv(
                path, header=None, dtype=str, encoding=encoding,
                sep=None, engine="python",  # sniff , ; tab
            )
            break
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError:
            return []
    else:
        raise ExtractionError(f"Could not decode the CSV file: {last_error}")
    body = _frame_to_text(frame)
    return [(1, body)] if body else []


# ------------------------------------------------------------------ images

def _extract_image(path: Path) -> list[Page]:
    from PIL import Image, ImageSequence

    pages: list[Page] = []
    with Image.open(path) as img:
        # Multi-page TIFFs have several frames; other images have one.
        for index, frame in enumerate(ImageSequence.Iterator(img), start=1):
            text = _ocr_image(frame.convert("RGB")).strip()
            if text:
                pages.append((index, text))
    return pages


# --------------------------------------------------------------------- txt

def _extract_txt(path: Path) -> list[Page]:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = raw.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    return [(1, text)] if text else []


# --------------------------------------------------------------- public API

_HANDLERS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".xlsx": _extract_xlsx,
    ".csv": _extract_csv,
    ".jpg": _extract_image,
    ".jpeg": _extract_image,
    ".png": _extract_image,
    ".tif": _extract_image,
    ".tiff": _extract_image,
    ".txt": _extract_txt,
}


def extract(path: str | Path) -> list[Page]:
    """Read a file and return a list of (page_number, text).

    Pages with no text are left out. Raises UnsupportedFileType for unknown
    extensions, FileNotFoundError if the path does not exist, and
    ExtractionError if the file is damaged or OCR is not available.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    handler = _HANDLERS.get(ext)
    if handler is None:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext or '(no extension)'}' for {path.name}. "
            f"Supported types: {', '.join(SUPPORTED_EXTENSIONS)}"
        )
    try:
        return handler(path)
    except ExtractionError:
        raise
    except Exception as exc:  # damaged / unreadable file
        raise ExtractionError(f"Could not read {path.name}: {exc}") from exc
