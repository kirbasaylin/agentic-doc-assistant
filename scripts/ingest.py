import argparse
from pathlib import Path

from app.config import get_settings
from app.ingestion import chunk_documents, load_pdfs
from app.vector_store import build_vector_store


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-dir", type=Path, default=settings.pdf_dir)
    parser.add_argument("--out", type=Path, default=settings.vector_store_path)
    args = parser.parse_args()

    print(f"Loading PDFs from {args.pdf_dir}")
    docs = load_pdfs(args.pdf_dir)
    n_files = len({d.metadata.get("source") for d in docs})
    print(f"  {len(docs)} pages from {n_files} files")

    chunks = chunk_documents(docs)
    print(f"  {len(chunks)} chunks")

    build_vector_store(chunks, persist_path=args.out)
    print(f"Saved index to {args.out}")


if __name__ == "__main__":
    main()
