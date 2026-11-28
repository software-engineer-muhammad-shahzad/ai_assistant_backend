"""Try the extractor on one file.

Run from D:\\ai_assitant:
    python -m backend.features.documents.ingestion.test_extract "C:\\full\\path\\to\\file.pdf"
"""
import sys

from backend.features.documents.ingestion.extractors import ExtractionError, extract

PREVIEW_CHARS = 300


def main() -> int:
    if len(sys.argv) != 2:
        print('Usage: python -m backend.features.documents.ingestion.test_extract "full path of a file"')
        return 2

    # Make sure any character prints correctly in the Windows console.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    path = sys.argv[1]
    try:
        pages = extract(path)
    except (ExtractionError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}")
        return 1

    print(f"File: {path}")
    print(f"Pages with text: {len(pages)}\n")
    for number, text in pages:
        print(f"--- Page {number} ({len(text)} characters) ---")
        print(text[:PREVIEW_CHARS])
        print()
    if not pages:
        print("No text was found in this file.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
