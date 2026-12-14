import streamlit as st

from ingest import DEFAULT_PDF_PATH, get_ingestion_status, ingest_pdf
from rag_pipeline import answer

st.set_page_config(
    page_title="NovaPay HR Policy Assistant",
    page_icon="📘",
    layout="wide",
)

SAMPLE_QUESTIONS = [
    "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
]

st.title("NovaPay HR Policy Assistant")
st.caption(
    "Corporate HR, Compensation & Benefits Policy Assistant — grounded strictly in "
    "`novapay_global_hr_manual_50p.pdf`."
)

# Sidebar: PDF & ChromaDB status
with st.sidebar:
    st.header("System Status")
    status = get_ingestion_status()

    if status["pdf_exists"]:
        st.success(f"PDF Loaded: `{DEFAULT_PDF_PATH.name}`")
    else:
        st.error(f"PDF Missing: `{DEFAULT_PDF_PATH}`")

    if status["db_exists"]:
        st.success("ChromaDB: Ready (Persistent)")
    else:
        st.warning("ChromaDB: Not Indexed")

    st.metric("Indexed Chunks", status["indexed_chunks"])

    if st.button("Re-check / Index PDF", use_container_width=True):
        with st.spinner("Checking PDF and ChromaDB index..."):
            res = ingest_pdf()
            st.info(res["message"])
            st.rerun()

# Session state for question input and history
if "question_input" not in st.session_state:
    st.session_state["question_input"] = ""
if "last_result" not in st.session_state:
    st.session_state["last_result"] = None
if "last_question" not in st.session_state:
    st.session_state["last_question"] = ""

st.subheader("Sample Assessment Questions")
cols = st.columns(1)
for idx, sq in enumerate(SAMPLE_QUESTIONS, start=1):
    if st.button(f"Q{idx}. {sq}", key=f"sample_q_{idx}", use_container_width=True):
        st.session_state["question_input"] = sq
        with st.spinner("Searching HR policy manual..."):
            st.session_state["last_question"] = sq
            st.session_state["last_result"] = answer(sq)

st.divider()
st.subheader("Ask a Policy Question")

with st.form("ask_form", clear_on_submit=False):
    user_question = st.text_input(
        "Enter your HR policy question:",
        value=st.session_state["question_input"],
        placeholder="e.g., What is the paid paternity leave policy?",
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted:
    st.session_state["question_input"] = user_question
    if user_question.strip():
        with st.spinner("Retrieving evidence from ChromaDB..."):
            st.session_state["last_question"] = user_question.strip()
            st.session_state["last_result"] = answer(user_question.strip())
    else:
        st.warning("Please enter a question.")

# Answer section
if st.session_state["last_result"] is not None:
    res = st.session_state["last_result"]
    st.subheader("Answer")
    st.markdown(f"**Question:** {st.session_state['last_question']}")

    if res["answer"] == "[not found]":
        st.warning("`[not found]` — No supporting evidence found in the NovaPay HR manual.")
    else:
        st.success(res["answer"])

    st.subheader("Source Page & Chunk References")
    if res["sources"]:
        for src in res["sources"]:
            # Parse page_X_chunk_Y
            parts = src.split("_")
            page_label = parts[1] if len(parts) >= 2 else "?"
            st.markdown(f"- **Page {page_label}** — `{src}`")
    else:
        st.info("No source chunks cited.")
