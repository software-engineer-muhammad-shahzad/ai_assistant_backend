"""Ingestion: reading files, cutting them into chunks, embedding, and saving (the pipeline)."""
from __future__ import annotations

import shutil
from array import array
from datetime import timedelta

import pytest

from backend.core import embeddings
from backend.core.config import settings
from backend.core.timeutil import utcnow
from backend.features.documents.ingestion import chunker, extractors, pipeline
from backend.features.documents.ingestion.extractors import ExtractionError, UnsupportedFileType, extract


# ------------------------------------------------------------------ extract

def test_text_files_in_several_encodings(tmp_path):
    (tmp_path / "a.txt").write_text("Plain text. Safety first.", encoding="utf-8")
    (tmp_path / "b.txt").write_bytes("Caf\xe9 safety rules".encode("cp1252"))
    (tmp_path / "c.txt").write_bytes("﻿With a BOM".encode("utf-8"))
    (tmp_path / "d.txt").write_text("  \n  ", encoding="utf-8")
    assert extract(tmp_path / "a.txt") == [(1, "Plain text. Safety first.")]
    assert extract(tmp_path / "b.txt") == [(1, "Café safety rules")]
    assert extract(tmp_path / "c.txt") == [(1, "With a BOM")]
    assert extract(tmp_path / "d.txt") == []                                # nothing to read


def test_urdu_text_is_read_correctly(tmp_path):
    (tmp_path / "u.txt").write_text("حفاظتی ہدایات: ہیلمٹ پہنیں۔", encoding="utf-8")
    assert extract(tmp_path / "u.txt") == [(1, "حفاظتی ہدایات: ہیلمٹ پہنیں۔")]


@pytest.mark.parametrize("raw,encoding", [("a,b,c\n1,2,3\n", "utf-8"), ("a;b;c\n1;2;3\n", "utf-8"),
                                          ("a\tb\tc\n1\t2\t3\n", "utf-8"), ("a,b,c\n1,2,3\n", "cp1252")])
def test_csv_separators_and_encodings(tmp_path, raw, encoding):
    path = tmp_path / "t.csv"
    path.write_bytes(raw.encode(encoding))
    (page_number, text), = extract(path)
    assert page_number == 1 and text.splitlines() == ["a | b | c", "1 | 2 | 3"]


def test_csv_keeps_codes_as_text(tmp_path):
    (tmp_path / "t.csv").write_text("code,qty\n007,F-12\n", encoding="utf-8")
    assert "007 | F-12" in extract(tmp_path / "t.csv")[0][1]               # not turned into numbers
    (tmp_path / "e.csv").write_text("", encoding="utf-8")
    with pytest.raises(ExtractionError):                                     # an empty CSV is reported, not silently accepted
        extract(tmp_path / "e.csv")


def test_xlsx_every_sheet_is_a_page(tmp_path):
    import openpyxl
    book = openpyxl.Workbook()
    book.active.title = "Checklist"
    book.active.append(["Item", "Status"])
    book.active.append(["Fire extinguisher", "OK"])
    book.create_sheet("Empty")
    book.create_sheet("Registers").append(["F-12", "007"])
    book.save(tmp_path / "t.xlsx")
    pages = extract(tmp_path / "t.xlsx")
    assert [p for p, _ in pages] == [1, 3]                                  # the empty sheet is left out
    assert pages[0][1].startswith("Sheet: Checklist") and "Fire extinguisher | OK" in pages[0][1]
    assert "F-12 | 007" in pages[1][1]


def test_docx_paragraphs_and_tables(tmp_path):
    import docx
    document = docx.Document()
    document.add_paragraph("Hot work needs a permit.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Gas", "Limit"
    table.cell(1, 0).text, table.cell(1, 1).text = "H2S", "10 ppm"
    document.save(tmp_path / "t.docx")
    text = extract(tmp_path / "t.docx")[0][1]
    assert "Hot work needs a permit." in text and "H2S" in text and "10 ppm" in text


def test_pptx_every_slide_is_a_page(tmp_path):
    from pptx import Presentation
    deck = Presentation()
    for title in ("Slide one", "Slide two"):
        slide = deck.slides.add_slide(deck.slide_layouts[5])
        slide.shapes.title.text = title
    deck.save(tmp_path / "t.pptx")
    pages = extract(tmp_path / "t.pptx")
    assert [p for p, _ in pages] == [1, 2] and "Slide one" in pages[0][1] and "Slide two" in pages[1][1]


def test_pdf_text_pages_keep_their_numbers(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    for text in ("First page about ladders and how they must be inspected before every single use.",
                 "Second page about fire extinguishers and the monthly inspection that is required."):
        doc.new_page().insert_text((72, 100), text, fontsize=11)
    doc.save(tmp_path / "t.pdf")
    pages = extract(tmp_path / "t.pdf")
    assert [p for p, _ in pages] == [1, 2] and "ladders" in pages[0][1] and "extinguishers" in pages[1][1]


def test_pdf_password_protected_is_refused(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 100), "secret " * 20)
    doc.save(tmp_path / "p.pdf", encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    with pytest.raises(ExtractionError, match="password"):
        extract(tmp_path / "p.pdf")


@pytest.mark.skipif(not shutil.which(settings.tesseract_cmd) and not __import__("os").path.isfile(settings.tesseract_cmd),
                    reason="Tesseract OCR is not installed")
def test_a_scanned_image_is_read_with_ocr(tmp_path):
    from PIL import Image, ImageDraw, ImageFont
    image = Image.new("RGB", (900, 200), "white")
    ImageDraw.Draw(image).text((20, 40), "SAFETY FIRST", fill="black", font=ImageFont.load_default(size=80))
    image.save(tmp_path / "scan.png")
    (_, text), = extract(tmp_path / "scan.png")
    assert "SAFETY" in text.upper()


def test_bad_files_give_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract(tmp_path / "missing.txt")
    (tmp_path / "x.exe").write_bytes(b"MZ")
    with pytest.raises(UnsupportedFileType, match="Supported types"):
        extract(tmp_path / "x.exe")
    (tmp_path / "noext").write_text("x")
    with pytest.raises(UnsupportedFileType):
        extract(tmp_path / "noext")
    (tmp_path / "broken.docx").write_bytes(b"this is not a zip file")
    with pytest.raises(ExtractionError, match="Could not read broken.docx"):
        extract(tmp_path / "broken.docx")
    assert {".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".txt", ".png"} <= set(extractors.SUPPORTED_EXTENSIONS)


# ------------------------------------------------------------------ chunk

def test_clean_text_tidies_spaces_and_blank_lines():
    assert chunker.clean_text("a  b\t\tc\r\n\r\n\r\n\r\nd \n e") == "a b c\n\nd\ne"


def test_chunks_keep_their_page_and_never_mix_pages():
    pages = [(1, "Page one sentence about ladders. " * 80), (3, "Page three is short but long enough."), (4, "   ")]
    chunks = chunker.chunk_pages(pages)
    assert {p for p, _ in chunks} == {1, 3}                                  # the blank page is left out
    assert all(len(text) <= settings.chunk_size for _, text in chunks)
    assert [p for p, _ in chunks].count(1) >= 3 and all("three" not in t for p, t in chunks if p == 1)


def test_chunks_overlap_and_tiny_pieces_are_dropped(monkeypatch):
    monkeypatch.setattr(settings, "chunk_size", 100)
    monkeypatch.setattr(settings, "chunk_overlap", 30)
    words = " ".join(f"word{i:03d}" for i in range(60))
    chunks = [t for _, t in chunker.chunk_pages([(1, words)])]
    assert len(chunks) > 3
    first_tail, second_head = chunks[0].split()[-2:], chunks[1].split()[:6]
    assert set(first_tail) & set(second_head)                                # the end of one chunk is repeated in the next
    assert chunker.chunk_pages([(1, "tiny")]) == []                           # shorter than MIN_CHUNK_CHARS


def test_urdu_sentences_are_split_at_the_urdu_full_stop(monkeypatch):
    monkeypatch.setattr(settings, "chunk_size", 60)
    monkeypatch.setattr(settings, "chunk_overlap", 0)
    text = "۔".join(f"یہ حفاظتی ہدایت نمبر {i} ہے" for i in range(1, 8)) + "۔"
    chunks = [t for _, t in chunker.chunk_pages([(1, text)])]
    assert len(chunks) > 1 and all(len(c) <= 60 for c in chunks)


def test_overlap_must_be_smaller_than_the_chunk_size(monkeypatch):
    monkeypatch.setattr(settings, "chunk_overlap", settings.chunk_size)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP"):
        chunker.chunk_pages([(1, "text " * 50)])


# ------------------------------------------------------------------ embed

def test_embed_texts_in_batches_of_the_set_size(monkeypatch, fake_embed):
    monkeypatch.setattr(settings, "embed_batch_size", 2)
    vectors = embeddings.embed_texts([f"text {i}" for i in range(5)])
    assert [len(batch) for batch in fake_embed.calls] == [2, 2, 1] and len(vectors) == 5
    assert all(isinstance(v, array) and v.typecode == "f" and len(v) == embeddings.EXPECTED_DIMENSIONS == 1024 for v in vectors)
    assert embeddings.embed_texts([]) == []


def test_embed_query_returns_one_vector(fake_embed):
    vector = embeddings.embed_query("what is ppe")
    assert len(vector) == 1024 and abs(sum(x * x for x in vector) - 1) < 1e-4


def test_embedding_errors_are_explained(monkeypatch):
    from backend.core import llm

    def down(**kwargs):
        raise ConnectionError("connection refused")
    monkeypatch.setattr(llm.ollama_client, "embed", lambda model=None, input=None, **k: down())
    with pytest.raises(embeddings.EmbeddingError, match="ollama pull"):
        embeddings.embed_texts(["x"])
    monkeypatch.setattr(llm.ollama_client, "embed", lambda model=None, input=None, **k: {"embeddings": [[0.1] * 1024]})
    with pytest.raises(embeddings.EmbeddingError, match="1 vectors for 2 texts"):
        embeddings.embed_texts(["a", "b"])


# ------------------------------------------------------------------ pipeline

TEXT = "Ladders must be inspected before every use. " * 30


def test_a_new_file_is_indexed(index_text, db):
    result = index_text("ladders.txt", TEXT)
    assert (result.status, result.chunks) == ("INDEXED", result.chunks) and result.chunks >= 1
    row = db.documents()["ladders.txt"]
    assert row["status"] == "READY" and row["chunk_count"] == result.chunks and row["page_count"] == 1
    assert db.count("pt_document_chunks") == result.chunks
    assert row["source_type"] == "KNOWLEDGE" and row["owner_user"] is None


def test_chunks_are_numbered_and_keep_pages(tmp_path, db):
    import docx
    document = docx.Document()
    document.add_paragraph("Paragraph about hot work permits. " * 60)
    document.save(tmp_path / "t.docx")
    pipeline.ingest_file(tmp_path / "t.docx")
    from backend.storage.oracle.connection import get_connection
    with get_connection() as conn:
        rows = conn.cursor().execute("SELECT chunk_index, page_number FROM pt_document_chunks ORDER BY chunk_index").fetchall()
    assert [r[0] for r in rows] == list(range(len(rows))) and {r[1] for r in rows} == {1}


def test_the_same_file_is_skipped_unless_forced_or_changed(index_text, db):
    assert index_text("a.txt", TEXT).status == "INDEXED"
    again = index_text("a.txt", TEXT)
    assert again.status == "SKIPPED" and "already indexed" in again.message
    assert index_text("a.txt", TEXT, force=True).status == "INDEXED"
    assert index_text("a.txt", TEXT + " A new sentence.").status == "INDEXED"       # changed content
    assert len(db.documents()) == 1 and db.count("pt_document_chunks") == db.documents()["a.txt"]["chunk_count"]


def test_user_uploads_keep_owner_and_expiry(index_text, db):
    when = utcnow() + timedelta(days=5)
    index_text("mine.txt", TEXT, owner="e1001", expires_at=when)
    row = db.documents()["mine.txt"]
    assert (row["source_type"], row["owner_user"]) == ("USER_UPLOAD", "e1001")
    index_text("mine.txt", TEXT, owner="e1002")                                   # same file, other owner: its own row
    assert db.count("pt_documents") == 2


def test_files_that_cannot_be_indexed_end_as_failed(tmp_path, db):
    blank = tmp_path / "blank.txt"
    blank.write_text("   \n ", encoding="utf-8")
    result = pipeline.ingest_file(blank)
    assert result.status == "FAILED" and "No text could be extracted" in result.message
    row = db.documents()["blank.txt"]
    assert row["status"] == "FAILED" and "No text" in row["error_message"] and row["chunk_count"] is None
    assert db.count("pt_document_chunks") == 0
    missing = pipeline.ingest_file(tmp_path / "gone.txt")
    assert missing.status == "FAILED" and "File not found" in missing.message and "gone.txt" not in db.documents()
    bad = tmp_path / "bad.txt"
    bad.write_text(TEXT)
    assert pipeline.ingest_file(bad, source_type="OTHER").status == "FAILED"


def test_a_failing_embedding_leaves_no_half_saved_document(tmp_path, monkeypatch, db):
    from backend.core import llm
    path = tmp_path / "e.txt"
    path.write_text(TEXT, encoding="utf-8")
    monkeypatch.setattr(llm.ollama_client, "embed", lambda **k: (_ for _ in ()).throw(ConnectionError("Ollama is down")))
    result = pipeline.ingest_file(path)
    assert result.status == "FAILED" and "EmbeddingError" in result.message
    assert db.documents()["e.txt"]["status"] == "FAILED" and db.count("pt_document_chunks") == 0


def test_mark_pending_shows_a_waiting_file(tmp_path, db):
    path = tmp_path / "p.txt"
    path.write_text(TEXT, encoding="utf-8")
    pipeline.mark_pending(path)
    assert db.documents()["p.txt"]["status"] == "PENDING"
    pipeline.mark_pending(path)                                                    # again: still one row
    assert db.count("pt_documents") == 1
    assert pipeline.ingest_file(path).status == "INDEXED" and db.documents()["p.txt"]["status"] == "READY"
    pipeline.mark_pending(path)                                                    # READY with the same content: untouched
    assert db.documents()["p.txt"]["status"] == "READY"
    path.write_text(TEXT + " More.", encoding="utf-8")
    pipeline.mark_pending(path)                                                    # changed file: shown as waiting again
    assert db.documents()["p.txt"]["status"] == "PENDING"


def test_file_hash_is_stable_and_content_based(tmp_path):
    (tmp_path / "a").write_bytes(b"same")
    (tmp_path / "b").write_bytes(b"same")
    (tmp_path / "c").write_bytes(b"different")
    assert pipeline.file_sha256(tmp_path / "a") == pipeline.file_sha256(tmp_path / "b") != pipeline.file_sha256(tmp_path / "c")
    assert len(pipeline.file_sha256(tmp_path / "a")) == 64
