# NovaPay HR Policy Assistant

## Project Introduction

**NovaPay HR Policy Assistant** is a Retrieval-Augmented Generation (RAG) system built for corporate HR, compensation, and benefits policy lookup. It answers employee and compliance questions strictly from the official 50-page **NovaPay Global Human Resources, Compensation & Benefits Manual** (`data/novapay_global_hr_manual_50p.pdf`) and returns `[not found]` whenever supporting evidence is absent from the document.

---

## Problem Statement

Enterprise HR policy manuals are lengthy and span multiple chapters covering employment grades, ESOPs, travel reimbursement caps, and leave entitlements. Manual lookup is slow, while general-purpose LLMs risk hallucinating corporate policies or mixing external assumptions with internal rules. A grounded RAG assistant is needed to retrieve exact policy clauses, cite page and chunk references, and refuse out-of-scope queries reliably.

---

## Objectives

1. Ingest the 50-page NovaPay HR manual (`novapay_global_hr_manual_50p.pdf`) while preserving 1-based page numbers.
2. Split extracted text into 800-character chunks with 150-character overlap and unique `page_<p>_chunk_<c>` IDs.
3. Generate 384-dimensional dense embeddings using `sentence-transformers/all-MiniLM-L6-v2` and persist them in `chroma_db/` without redundant re-embedding.
4. Implement `answer(question: str) -> dict` in `rag_pipeline.py` with strict PDF-only grounding, source citations, and exact `[not found]` fallback.
5. Provide a clean Streamlit web interface (`app.py`) and automated `pytest` verification (`tests/test_rag.py`).

---

## Technology Stack

- **Language**: Python 3.14
- **PDF Parsing**: `pypdf`
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database**: `chromadb` (persistent local storage in `chroma_db/`)
- **UI**: `streamlit`
- **Optional LLM Synthesis**: `google-genai` (optional; reads `GEMINI_API_KEY` from `.env` if provided; the system runs fully offline with deterministic extractive grounding when no key is set)
- **Environment Management**: `python-dotenv`
- **Testing**: `pytest`

---

## RAG Architecture Diagram

```mermaid
flowchart LR
    PDF["novapay_global_hr_manual_50p.pdf (50 pages)"] --> PyPDF["PyPDF Page Extractor"]
    PyPDF --> Chunker["Character Chunker (size=800, overlap=150)"]
    Chunker --> Embedder["sentence-transformers/all-MiniLM-L6-v2"]
    Embedder --> Chroma["Persistent ChromaDB (chroma_db/)"]
    User["User / Assessment Query"] --> QEmbed["Query Embedding"]
    QEmbed --> Chroma
    Chroma --> Retriever["Top-K Retrieval + Relevance Check"]
    Retriever -->|Evidence Found| Synthesizer["Grounded Extractive / Optional Gemini Synthesis"]
    Retriever -->|Insufficient Evidence| NotFound["[not found]"]
    Synthesizer --> UI["Streamlit UI (app.py) & answer() API"]
    NotFound --> UI
```

---

## Component Explanations

### PDF Ingestion (`ingest.py`)
`extract_pages()` uses `pypdf.PdfReader` to read all 50 pages of `data/novapay_global_hr_manual_50p.pdf`, preserving 1-based page numbers (`page: 1..50`). `ingest_pdf()` computes a SHA-256 hash of the PDF and compares it with `chroma_db/ingest_manifest.json` so embeddings are not regenerated when the PDF and configuration are unchanged.

### Chunking
`chunk_pages()` splits each page's text into **800-character** chunks with **150-character** overlap (step size = 650 characters). Each chunk receives a deterministic ID (`page_<page>_chunk_<idx>`, e.g., `page_11_chunk_1`) and metadata (`page`, `chunk_index`, `chunk_id`, `source`), yielding **147 chunks** across the 50 pages.

### Embeddings
`load_sentence_transformer()` loads `sentence-transformers/all-MiniLM-L6-v2` (from local cache when available) and encodes chunks and queries into L2-normalized 384-dimensional vectors.

### ChromaDB
`chromadb.PersistentClient(path="chroma_db")` stores the `novapay_hr_policy` collection on disk using cosine distance (`hnsw:space: cosine`), persisting chunk texts, embeddings, metadata, and IDs across restarts.

### Retrieval Workflow (`rag_pipeline.py`)
1. The query is embedded with `all-MiniLM-L6-v2` and matched against ChromaDB (`top_k=8`).
2. Each candidate chunk is scored using cosine similarity (`1 - distance`) and stopword-filtered lexical coverage.
3. Relevance thresholds (`similarity >= 0.38`, `lexical_coverage >= 0.30`, `matched_count >= 2`) filter out unsupported matches.
4. Sentence-level scoring extracts the most relevant grounded sentences (and optionally refines phrasing via Gemini if `GEMINI_API_KEY` is set in `.env`), returning `[not found]` with `sources: []` if evidence is missing.

---

## Required `answer()` Function

Implemented in `rag_pipeline.py`:

```python
def answer(question: str) -> dict:
    """
    Returns:
    {
        "answer": "answer text",
        "sources": ["page_1_chunk_1"]
    }
    """
```

---

## Installation & Execution Commands

### Installation
```bash
pip install -r requirements.txt
```

### Execution
```bash
# 1. Ingest PDF into ChromaDB (skips if already indexed and unchanged)
python ingest.py

# 2. Run the 5 assessment questions and save assessment_results.json
python main.py

# 3. Launch the Streamlit web UI
streamlit run app.py
```

### Run Automated Tests
```bash
pytest -v tests/test_rag.py
```

---

## Assessment Questions & Actual Results

All five questions were executed directly against `data/novapay_global_hr_manual_50p.pdf` (50 pages, 147 indexed chunks) via `python main.py` and saved in `assessment_results.json`:

| ID | Question | Actual Generated Answer | Source References | Expected vs Actual |
|---|---|---|---|---|
| **Q1** | What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers? | All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. Full-time Band-3 and above engineers receive equity grants under the NovaPay 2026 ESOP Plan. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | `['page_11_chunk_1']` | **Match** — Correctly identifies 1-year (12-month) cliff and 4-year (48-month) total vesting schedule with page 11 citation. |
| **Q2** | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` | `[]` | **Match** — Out-of-scope topic not in HR manual; correctly returns `[not found]`. |
| **Q3** | What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities? | For Tier-1 international cities (specifically London, New York, Tokyo, Zurich, and Singapore), the maximum daily hotel lodging reimbursement cap is $350 USD per night (excluding local occupancy taxes). | `['page_27_chunk_1']` | **Match** — Correctly extracts `$350 USD per night` limit with page 27 citation. |
| **Q4** | How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken? | All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | `['page_39_chunk_1']` | **Match** — Correctly extracts `6 weeks (30 working days)` and `within 6 months (26 weeks)` with page 39 citation. |
| **Q5** | What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card? | `[not found]` | `[]` | **Match** — Out-of-scope consumer product question not in HR manual; correctly returns `[not found]`. |

---

## Screenshots

![NovaPay HR Policy Assistant Streamlit UI](screenshots/streamlit_app.png)

Screenshot file: `screenshots/streamlit_app.png`

---

## Testing Results

Executed `pytest -v tests/test_rag.py`:

- `test_pdf_loading`: **PASSED**
- `test_chunk_creation`: **PASSED**
- `test_embeddings_dimension`: **PASSED**
- `test_chromadb_persistence_and_reload`: **PASSED**
- `test_answer_function_and_sources`: **PASSED**
- `test_not_found_handling`: **PASSED**
- `test_five_assessment_questions`: **PASSED**

Result: **7 passed**.
