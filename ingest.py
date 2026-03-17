"""CLI script to ingest documents from JSON, Markdown, or plain text files."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import retriever


def _file_id(path: str, chunk_index: int = 0) -> str:
    return hashlib.sha256(f"{path}:{chunk_index}".encode()).hexdigest()[:16]


def _chunk_text(text: str, max_chars: int = 1500, overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks."""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + max_chars
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


def ingest_json(path: Path) -> int:
    """Ingest a JSON file. Expects [{"id", "text", "metadata"?}, ...]."""
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]
    return retriever.add_documents(data)


def ingest_text(path: Path) -> int:
    """Ingest a text or markdown file, chunked automatically."""
    text = path.read_text()
    chunks = _chunk_text(text)
    docs = [
        {
            "id": _file_id(str(path), i),
            "text": chunk,
            "metadata": {"source": path.name, "chunk": i},
        }
        for i, chunk in enumerate(chunks)
    ]
    return retriever.add_documents(docs)


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the knowledge base.")
    parser.add_argument("files", nargs="+", help="Files to ingest (.json, .md, .txt)")
    args = parser.parse_args()

    total = 0
    for filepath in args.files:
        path = Path(filepath)
        if not path.exists():
            print(f"Skipping {filepath}: not found")
            continue

        if path.suffix == ".json":
            count = ingest_json(path)
        else:
            count = ingest_text(path)

        print(f"Ingested {count} chunk(s) from {path.name}")
        total += count

    stats = retriever.collection_stats()
    print(f"\nTotal ingested: {total} | Collection size: {stats['document_count']}")


if __name__ == "__main__":
    main()
