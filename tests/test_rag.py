import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import chromadb
from sentence_transformers import SentenceTransformer

from ingest import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_PDF_PATH,
    EMBEDDING_MODEL_NAME,
    chunk_pages,
    extract_pages,
    ingest_pdf,
    load_sentence_transformer,
)
from rag_pipeline import answer


def test_pdf_loading():
    pages = extract_pages(DEFAULT_PDF_PATH)
    assert len(pages) > 0, "Expected at least one extracted page from PDF"
    assert pages[0]["page"] == 1
    assert isinstance(pages[0]["text"], str) and len(pages[0]["text"]) > 0


def test_chunk_creation():
    pages = extract_pages(DEFAULT_PDF_PATH)
    chunks = chunk_pages(pages, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP)
    assert len(chunks) >= len(pages)
    seen_ids = set()
    for chunk in chunks:
        assert chunk["id"] not in seen_ids
        seen_ids.add(chunk["id"])
        assert len(chunk["text"]) <= CHUNK_SIZE
        assert "page" in chunk["metadata"]
        assert chunk["metadata"]["chunk_id"] == chunk["id"]


def test_embeddings_dimension():
    model = load_sentence_transformer(EMBEDDING_MODEL_NAME)
    vec = model.encode(["NovaPay HR policy test"], normalize_embeddings=True)
    assert vec.shape == (1, 384)


def test_chromadb_persistence_and_reload(tmp_path: Path):
    test_chroma_dir = tmp_path / "chroma_test"
    res1 = ingest_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        chroma_dir=test_chroma_dir,
        collection_name="test_collection",
    )
    assert res1["status"] == "ingested"
    assert res1["chunks"] > 0

    # Reload from disk and verify skip when unchanged
    res2 = ingest_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        chroma_dir=test_chroma_dir,
        collection_name="test_collection",
    )
    assert res2["status"] == "skipped"
    assert res2["chunks"] == res1["chunks"]

    # Verify persistent ChromaDB client reload
    client = chromadb.PersistentClient(path=str(test_chroma_dir))
    collection = client.get_collection(name="test_collection")
    assert collection.count() == res1["chunks"]


def test_answer_function_and_sources():
    res = answer(
        "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?"
    )
    assert isinstance(res, dict)
    assert "answer" in res and "sources" in res
    assert isinstance(res["answer"], str) and len(res["answer"]) > 0
    assert res["answer"] != "[not found]"
    assert isinstance(res["sources"], list) and len(res["sources"]) > 0
    assert all(s.startswith("page_") and "_chunk_" in s for s in res["sources"])


def test_not_found_handling():
    res = answer("Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?")
    assert res["answer"] == "[not found]"
    assert res["sources"] == []

    res_empty = answer("   ")
    assert res_empty["answer"] == "[not found]"
    assert res_empty["sources"] == []


def test_five_assessment_questions():
    # Ensure production ChromaDB is populated
    ingest_pdf(
        pdf_path=DEFAULT_PDF_PATH,
        chroma_dir=DEFAULT_CHROMA_DIR,
        collection_name=DEFAULT_COLLECTION_NAME,
    )

    q1 = answer(
        "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?"
    )
    q2 = answer(
        "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?"
    )
    q3 = answer(
        "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?"
    )
    q4 = answer(
        "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?"
    )
    q5 = answer(
        "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?"
    )

    assert q1["answer"] != "[not found]" and len(q1["sources"]) > 0
    assert q2["answer"] == "[not found]" and q2["sources"] == []
    assert q3["answer"] != "[not found]" and len(q3["sources"]) > 0
    assert q4["answer"] != "[not found]" and len(q4["sources"]) > 0
    assert q5["answer"] == "[not found]" and q5["sources"] == []
