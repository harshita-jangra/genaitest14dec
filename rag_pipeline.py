import os
import re
from pathlib import Path
from typing import Any

import chromadb
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from ingest import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    ingest_pdf,
    load_sentence_transformer,
)

load_dotenv()

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can",
    "could", "did", "do", "does", "for", "from", "had", "has", "have", "how",
    "in", "into", "is", "it", "its", "many", "may", "might", "much", "must",
    "of", "on", "or", "our", "out", "per", "shall", "should", "such", "taken",
    "than", "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "under", "was", "were", "what", "when", "where", "which",
    "who", "will", "with", "within", "would", "you", "your",
}

_MODEL_CACHE: dict[str, SentenceTransformer] = {}
_CLIENT_CACHE: dict[str, chromadb.PersistentClient] = {}


def _get_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    if model_name not in _MODEL_CACHE:
        _MODEL_CACHE[model_name] = load_sentence_transformer(model_name)
    return _MODEL_CACHE[model_name]


def _get_collection(
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> chromadb.Collection:
    chroma_path = str(Path(chroma_dir).resolve())
    if chroma_path not in _CLIENT_CACHE:
        _CLIENT_CACHE[chroma_path] = chromadb.PersistentClient(path=chroma_path)
    client = _CLIENT_CACHE[chroma_path]

    try:
        collection = client.get_collection(name=collection_name)
        if collection.count() == 0:
            raise ValueError("Collection is empty")
        return collection
    except Exception:
        ingest_pdf(chroma_dir=Path(chroma_dir), collection_name=collection_name)
        return client.get_collection(name=collection_name)


def _tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def _token_matches(q_token: str, target_tokens: set[str], target_text_lower: str) -> bool:
    if q_token in target_tokens:
        return True
    # Handle simple plural/inflection variants (e.g. esop/esops, city/cities, engineer/engineers)
    if len(q_token) >= 4:
        stem = q_token.rstrip("s")
        if stem in target_tokens or any(t.startswith(stem) for t in target_tokens):
            return True
    if len(q_token) >= 3 and q_token in target_text_lower:
        return True
    return False


def _split_sentences(text: str) -> list[str]:
    # Remove repetitive PDF page/chapter headers and divider lines
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("NovaPay Global Human Resources") or stripped.startswith("Document Page "):
            continue
        if re.match(r"^CHAPTER\s+\d+\s*\|", stripped):
            continue
        if re.match(r"^=+$", stripped):
            continue
        if re.match(r"^SECTION\s+\d+(\.\d+)?:", stripped):
            continue
        if stripped.isupper() and len(stripped.split()) <= 8:
            continue
        cleaned_lines.append(stripped)

    normalized = re.sub(r"\s+", " ", " ".join(cleaned_lines)).strip()
    if not normalized:
        normalized = re.sub(r"\s+", " ", text).strip()

    # Split on sentence boundaries while avoiding splitting on decimals like 1.5
    raw_sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", normalized)
    sentences: list[str] = []
    for s in raw_sentences:
        s = s.strip()
        if len(s) >= 15:
            sentences.append(s)
    return sentences if sentences else ([normalized] if normalized else [])


def _retrieve_chunks(
    question: str,
    top_k: int = 8,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> list[dict[str, Any]]:
    collection = _get_collection(chroma_dir=chroma_dir, collection_name=collection_name)
    total = collection.count()
    if total == 0:
        return []

    model = _get_embedding_model()
    query_embedding = model.encode([question], show_progress_bar=False, normalize_embeddings=True).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, total),
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    q_tokens = _tokenize(question)
    retrieved: list[dict[str, Any]] = []

    for doc, meta, dist in zip(docs, metas, dists):
        similarity = max(0.0, 1.0 - float(dist))
        doc_lower = doc.lower()
        doc_tokens = set(_tokenize(doc))

        matched_tokens = [
            qt for qt in q_tokens if _token_matches(qt, doc_tokens, doc_lower)
        ]
        lexical_coverage = len(matched_tokens) / max(len(q_tokens), 1)
        combined_score = 0.65 * similarity + 0.35 * lexical_coverage

        chunk_id = meta.get("chunk_id") or f"page_{meta.get('page', '?')}_chunk_{meta.get('chunk_index', '?')}"
        retrieved.append(
            {
                "chunk_id": chunk_id,
                "page": meta.get("page"),
                "text": doc,
                "similarity": similarity,
                "lexical_coverage": lexical_coverage,
                "matched_count": len(matched_tokens),
                "combined_score": combined_score,
            }
        )

    retrieved.sort(key=lambda x: x["combined_score"], reverse=True)
    return retrieved


def _try_gemini_answer(question: str, context_chunks: list[dict[str, Any]]) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        context_block = "\n\n".join(
            f"[{c['chunk_id']} | Page {c['page']}]\n{c['text']}" for c in context_chunks
        )
        prompt = (
            "You are a strict corporate HR policy assistant.\n"
            "Answer the user's question using ONLY the provided PDF context below.\n"
            "Do NOT use any outside knowledge or assumptions.\n"
            "If the exact answer is not explicitly stated in the provided context, "
            "reply with exactly: [not found]\n"
            "Keep the answer concise, accurate, and factual.\n\n"
            f"CONTEXT:\n{context_block}\n\n"
            f"QUESTION: {question}\n"
            "ANSWER:"
        )
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=prompt,
        )
        text = (response.text or "").strip()
        if text:
            return text
    except Exception:
        return None
    return None


def _extractive_answer(question: str, chunks: list[dict[str, Any]]) -> tuple[str, list[str]]:
    q_tokens = _tokenize(question)
    if not q_tokens or not chunks:
        return "[not found]", []

    # Check if any chunk has sufficient semantic + lexical evidence
    relevant_chunks = [
        c for c in chunks
        if c["similarity"] >= 0.38 and c["lexical_coverage"] >= 0.30 and c["matched_count"] >= 2
    ]

    if not relevant_chunks:
        return "[not found]", []

    best_chunk = relevant_chunks[0]
    # Also require strong overall evidence on the best chunk
    if best_chunk["similarity"] < 0.42 and best_chunk["lexical_coverage"] < 0.45:
        return "[not found]", []

    wants_numeric = any(
        kw in question.lower()
        for kw in ("what is", "how many", "limit", "usd", "apr", "rate", "period", "schedule", "weeks", "cliff")
    )

    candidate_sentences: list[dict[str, Any]] = []
    for chunk in relevant_chunks[:4]:
        for sent in _split_sentences(chunk["text"]):
            sent_lower = sent.lower()
            sent_tokens = set(_tokenize(sent))
            matches = [qt for qt in q_tokens if _token_matches(qt, sent_tokens, sent_lower)]
            sent_cov = len(matches) / max(len(q_tokens), 1)
            has_number = 1.0 if re.search(r"\d", sent) else 0.0
            score = (
                0.55 * sent_cov
                + 0.30 * chunk["similarity"]
                + (0.15 * has_number if wants_numeric else 0.0)
            )
            candidate_sentences.append(
                {
                    "sentence": sent,
                    "chunk_id": chunk["chunk_id"],
                    "score": score,
                    "matches": len(matches),
                    "sent_cov": sent_cov,
                }
            )

    if not candidate_sentences:
        return "[not found]", []

    candidate_sentences.sort(key=lambda x: x["score"], reverse=True)
    top_sent = candidate_sentences[0]

    # Verify the top sentence actually has meaningful overlap with the question
    if top_sent["matches"] < 2 and top_sent["sent_cov"] < 0.35:
        return "[not found]", []

    selected_sentences: list[str] = []
    used_sources: list[str] = []
    seen_texts: set[str] = set()

    for item in candidate_sentences:
        if len(selected_sentences) >= 3:
            break
        if item["score"] < top_sent["score"] * 0.65 and len(selected_sentences) >= 1:
            continue
        if item["matches"] < 1:
            continue
        norm = item["sentence"].lower()
        if norm not in seen_texts:
            seen_texts.add(norm)
            selected_sentences.append(item["sentence"])
            if item["chunk_id"] not in used_sources:
                used_sources.append(item["chunk_id"])

    if not selected_sentences:
        return "[not found]", []

    return " ".join(selected_sentences), used_sources


def answer(
    question: str,
    chroma_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> dict[str, Any]:
    """
    Answer a question using ONLY the indexed NovaPay HR Manual PDF.

    Returns:
    {
        "answer": "answer text",
        "sources": ["page_1_chunk_1"]
    }
    """
    if not question or not question.strip():
        return {"answer": "[not found]", "sources": []}

    retrieved = _retrieve_chunks(
        question.strip(),
        top_k=8,
        chroma_dir=chroma_dir,
        collection_name=collection_name,
    )

    if not retrieved:
        return {"answer": "[not found]", "sources": []}

    # First check evidence via extractive grounding
    extractive_text, extractive_sources = _extractive_answer(question, retrieved)
    if extractive_text == "[not found]":
        return {"answer": "[not found]", "sources": []}

    # Optionally enhance phrasing with Gemini if GEMINI_API_KEY is configured
    top_context = [c for c in retrieved if c["chunk_id"] in extractive_sources] or retrieved[:3]
    gemini_text = _try_gemini_answer(question, top_context)
    if gemini_text is not None:
        if gemini_text.strip().lower() == "[not found]" or "[not found]" in gemini_text.lower():
            return {"answer": "[not found]", "sources": []}
        return {"answer": gemini_text, "sources": [c["chunk_id"] for c in top_context]}

    return {"answer": extractive_text, "sources": extractive_sources}
