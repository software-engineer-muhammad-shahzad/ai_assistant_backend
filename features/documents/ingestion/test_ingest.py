"""Ingest one file into the database, then show what was stored.

Run from D:\\ai_assitant (run it twice: the second run should say SKIPPED):
    python -m backend.features.documents.ingestion.test_ingest "C:\\full\\path\\to\\file.pdf"
"""
import sys
from pathlib import Path

from backend.features.documents.ingestion.pipeline import ingest_file
from backend.storage import storage


def main() -> int:
    if len(sys.argv) != 2:
        print('Usage: python -m backend.features.documents.ingestion.test_ingest "full path of a file"')
        return 2

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = Path(sys.argv[1])

    result = ingest_file(path)
    print("Result")
    print(f"  file:    {result.file_name}")
    print(f"  status:  {result.status}")
    print(f"  chunks:  {result.chunks}")
    print(f"  message: {result.message}")

    try:
        row, chunk_count = storage().documents.inspect_by_path(str(path.resolve()))
        print("\nDocument row in the database")
        if row is None:
            print("  (no row found)")
        else:
            for name, value in row.items():
                print(f"  {name:<14} {value}")
            print(f"\nChunks stored for this document: {chunk_count}")
    except Exception as exc:
        print(f"\nCould not read the database: {exc}")
        return 1

    return 0 if result.status != "FAILED" else 1


if __name__ == "__main__":
    sys.exit(main())
