# NovaPay HR Policy Assistant

Corporate HR, Compensation & Benefits Policy Assistant powered by Retrieval-Augmented Generation (RAG) over the official **NovaPay Global Human Resources, Compensation & Benefits Manual** (`data/novapay_global_hr_manual_50p.pdf`).

The system strictly answers using only the indexed PDF content and returns `[not found]` when supporting evidence is unavailable.

---

## Architecture Diagram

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

## RAG Workflow

1. **PDF Ingestion (`ingest.py`)**: Extracts text from all 50 pages of `data/novapay_global_hr_manual_50p.pdf` while preserving 1-based page numbers.
2. **Chunking**: Splits each page into 800-character chunks with 150-character overlap and assigns deterministic unique IDs (`page_<page>_chunk_<idx>`).
3. **Embeddings**: Encodes chunks into 384-dimensional normalized vectors using `sentence-transformers/all-MiniLM-L6-v2`.
4. **ChromaDB Persistence**: Stores documents, embeddings, page metadata, and chunk IDs in `chroma_db/` with an `ingest_manifest.json` SHA-256 fingerprint so embeddings are not regenerated unless the PDF or ingestion configuration changes.
5. **Retrieval & Evidence Check (`rag_pipeline.py`)**: Queries ChromaDB using cosine similarity, computes combined semantic + lexical coverage scores, and verifies evidence thresholds.
6. **Grounded Answer Generation**: Uses extractive sentence scoring (or optional Google Gemini API via `GEMINI_API_KEY` in `.env`) strictly constrained to retrieved chunks; returns `[not found]` with empty sources when evidence is absent.

---

## Technology Stack

- **Language**: Python 3.14
- **PDF Parsing**: `pypdf`
- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Database**: `chromadb` (persistent local storage in `chroma_db/`)
- **UI**: `streamlit`
- **Optional LLM**: `google-genai` (configured via `.env` `GEMINI_API_KEY`; offline extractive mode works without any API key)
- **Configuration**: `python-dotenv`
- **Testing**: `pytest`

---

## Required `answer` Function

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

```bash
pip install -r requirements.txt
python ingest.py
python main.py
streamlit run app.py
```

Run tests:

```bash
pytest -v tests/test_rag.py
```

---

## Assessment Questions & Actual Results

All five questions were executed against `data/novapay_global_hr_manual_50p.pdf` (50 pages, 147 indexed chunks) via `python main.py`:

| ID | Question | Actual Generated Answer | Source References | Expected vs Actual |
|---|---|---|---|---|
| **Q1** | What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers? | All Band-3 ESOP grants are governed by a mandatory 1-year (12-month) cliff period, at the completion of which 25% of the granted options vest. Full-time Band-3 and above engineers receive equity grants under the NovaPay 2026 ESOP Plan. The total vesting schedule is 4 years (48 months), with the remaining 75% vesting in equal quarterly installments over the subsequent 12 quarters. | `['page_11_chunk_1']` | **Match** — Correctly identifies 1-year (12-month) cliff and 4-year (48-month) total vesting schedule with page 11 citation. |
| **Q2** | Which items are listed on the 4th-floor cafeteria lunch menu for this Friday? | `[not found]` | `[]` | **Match** — Out-of-scope topic not in HR manual; correctly returns `[not found]`. |
| **Q3** | What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities? | For Tier-1 international cities (specifically London, New York, Tokyo, Zurich, and Singapore), the maximum daily hotel lodging reimbursement cap is $350 USD per night (excluding local occupancy taxes). | `['page_27_chunk_1']` | **Match** — Correctly extracts `$350 USD per night` limit with page 27 citation. |
| **Q4** | How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken? | All full-time NovaPay employees globally are entitled to 6 weeks (30 working days) of 100% paid paternity leave following the birth or legal adoption of a child. This 6-week paid paternity leave must be taken within 6 months (26 weeks) of the date of birth or adoption placement. | `['page_39_chunk_1']` | **Match** — Correctly extracts `6 weeks (30 working days)` and `within 6 months (26 weeks)` with page 39 citation. |
| **Q5** | What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card? | `[not found]` | `[]` | **Match** — Out-of-scope consumer product question not in HR manual; correctly returns `[not found]`. |

---

## Screenshot

Streamlit UI screenshot captured at:

`screenshots/streamlit_app.png`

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

Result: **7 passed in 4.39s**.
