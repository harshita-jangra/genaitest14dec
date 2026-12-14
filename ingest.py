import hashlib
import json
import os
from pathlib import Path
from typing import Any

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = BASE_DIR / "data" / "novapay_global_hr_manual_50p.pdf"
DEFAULT_CHROMA_DIR = BASE_DIR / "chroma_db"
DEFAULT_COLLECTION_NAME = "novapay_hr_policy"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
MANIFEST_FILENAME = "ingest_manifest.json"


def load_sentence_transformer(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load SentenceTransformer from local cache first, falling back to download."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def extract_pages(pdf_path: Path = DEFAULT_PDF_PATH) -> list[dict[str, Any]]:
    """Extract text from all pages of the PDF, preserving 1-based page numbers."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF not found at {pdf_path}. Please download it and place it at {pdf_path}."
        )

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, Any]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"page": idx, "text": text})
    return pages


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size")

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        start += step

    return chunks


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    source_name: str = DEFAULT_PDF_PATH.name,
) -> list[dict[str, Any]]:
    """Chunk each extracted page into unique ID chunks with page metadata."""
    all_chunks: list[dict[str, Any]] = []
    for page_entry in pages:
        page_num = page_entry["page"]
        page_text = page_entry["text"]
        page_chunks = chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
        for chunk_idx, text_piece in enumerate(page_chunks, start=1):
            chunk_id = f"page_{page_num}_chunk_{chunk_idx}"
            all_chunks.append(
                {
                    "id": chunk_id,
                    "text": text_piece,
                    "metadata": {
                        "page": page_num,
                        "chunk_index": chunk_idx,
                        "chunk_id": chunk_id,
                        "source": source_name,
                    },
                }
            )
    return all_chunks


def _load_manifest(chroma_dir: Path) -> dict[str, Any] | None:
    manifest_path = chroma_dir / MANIFEST_FILENAME
    if not manifest_path.exists():
        return None
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def _save_manifest(chroma_dir: Path, manifest: dict[str, Any]) -> None:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = chroma_dir / MANIFEST_FILENAME
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def get_ingestion_status(
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, Any]:
    """Return current status of the PDF and ChromaDB index."""
    chroma_dir = Path(chroma_dir)
    manifest = _load_manifest(chroma_dir)
    pdf_exists = DEFAULT_PDF_PATH.exists()
    db_exists = chroma_dir.exists()
    indexed_chunks = 0

    if db_exists:
        try:
            client = chromadb.PersistentClient(path=str(chroma_dir))
            collection = client.get_collection(name=collection_name)
            indexed_chunks = collection.count()
        except Exception:
            indexed_chunks = 0

    return {
        "pdf_exists": pdf_exists,
        "pdf_path": str(DEFAULT_PDF_PATH),
        "db_exists": db_exists and indexed_chunks > 0,
        "chroma_dir": str(chroma_dir),
        "collection_name": collection_name,
        "indexed_chunks": indexed_chunks,
        "manifest": manifest,
    }


def ingest_pdf(
    pdf_path: Path = DEFAULT_PDF_PATH,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    embedding_model_name: str = EMBEDDING_MODEL_NAME,
    force: bool = False,
) -> dict[str, Any]:
    """
    Ingest the PDF into persistent ChromaDB.
    Skips regeneration if PDF hash and ingestion configuration have not changed.
    """
    pdf_path = Path(pdf_path)
    chroma_dir = Path(chroma_dir)

    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found at {pdf_path}. "
            f"Please download it manually and place it at {pdf_path}."
        )

    pdf_hash = compute_file_sha256(pdf_path)
    expected_config = {
        "pdf_filename": pdf_path.name,
        "pdf_sha256": pdf_hash,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "embedding_model": embedding_model_name,
        "collection_name": collection_name,
    }

    chroma_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_dir))

    existing_manifest = _load_manifest(chroma_dir)
    if not force and existing_manifest is not None:
        config_matches = all(
            existing_manifest.get(k) == v for k, v in expected_config.items()
        )
        if config_matches:
            try:
                collection = client.get_collection(name=collection_name)
                count = collection.count()
                if count > 0 and count == existing_manifest.get("total_chunks"):
                    return {
                        "status": "skipped",
                        "message": "PDF and configuration unchanged; using existing ChromaDB index.",
                        "pages": existing_manifest.get("total_pages", 0),
                        "chunks": count,
                    }
            except Exception:
                pass

    pages = extract_pages(pdf_path)
    chunks = chunk_pages(
        pages,
        chunk_size=chunk_size,
        overlap=overlap,
        source_name=pdf_path.name,
    )

    if not chunks:
        raise ValueError(f"No text chunks could be extracted from {pdf_path}.")

    model = load_sentence_transformer(embedding_model_name)
    texts = [c["text"] for c in chunks]
    ids = [c["id"] for c in chunks]
    metadatas = [c["metadata"] for c in chunks]

    embeddings = model.encode(texts, show_progress_bar=False, normalize_embeddings=True).tolist()

    # Recreate collection cleanly so stale chunks are never left behind
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )

    # Add in batches to avoid any batch size limits
    batch_size = 100
    for start in range(0, len(chunks), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end],
            metadatas=metadatas[start:end],
        )

    manifest = {
        **expected_config,
        "total_pages": len(pages),
        "total_chunks": len(chunks),
    }
    _save_manifest(chroma_dir, manifest)

    return {
        "status": "ingested",
        "message": f"Successfully ingested {len(pages)} pages into {len(chunks)} chunks.",
        "pages": len(pages),
        "chunks": len(chunks),
    }


if __name__ == "__main__":
    result = ingest_pdf()
    print(f"[{result['status'].upper()}] {result['message']} (chunks={result['chunks']})")
