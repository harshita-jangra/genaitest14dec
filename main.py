import json
from pathlib import Path

from ingest import ingest_pdf
from rag_pipeline import answer

ASSESSMENT_QUESTIONS = [
    (
        "Q1",
        "What is the cliff period and total vesting schedule for Employee Stock Ownership Plans (ESOPs) granted to Band-3 engineers?",
    ),
    (
        "Q2",
        "Which items are listed on the 4th-floor cafeteria lunch menu for this Friday?",
    ),
    (
        "Q3",
        "What is the maximum daily hotel-lodging reimbursement limit, in USD, for employee business travel to Tier-1 international cities?",
    ),
    (
        "Q4",
        "How many weeks of paid paternity leave are full-time employees entitled to, and within what period after the child's birth must the leave be taken?",
    ),
    (
        "Q5",
        "What annual percentage rate (APR) is charged on NovaPay's consumer gold credit card?",
    ),
]


def run_assessment() -> list[dict]:
    ingest_status = ingest_pdf()
    print(f"Ingestion: {ingest_status['status']} - {ingest_status['message']}")
    print("=" * 80)

    results = []
    for qid, question in ASSESSMENT_QUESTIONS:
        res = answer(question)
        entry = {
            "id": qid,
            "question": question,
            "answer": res["answer"],
            "sources": res["sources"],
        }
        results.append(entry)
        print(f"{qid}: {question}")
        print(f"Answer : {res['answer']}")
        print(f"Sources: {res['sources']}")
        print("-" * 80)

    output_path = Path(__file__).resolve().parent / "assessment_results.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {output_path}")
    return results


if __name__ == "__main__":
    run_assessment()
