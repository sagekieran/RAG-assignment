"""Recall Evaluation - Measures: Relevant Retrieved / Total Relevant

Recall answers: "Of all relevant docs, how many did we find?"
Complements Precision which answers: "Of retrieved docs, how many are relevant?"
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import retrieve_documents

DEFAULT_K = 5

# Test cases with expected source files that SHOULD be retrieved
# These are docs we KNOW are relevant to each query
TEST_CASES = [
    {
        "id": "oauth",
        "question": "How does OAuth2 authentication work?",
        "expected_sources": ["apps-account-tests-Feature-OAuth2-README.md"],
    },
    {
        "id": "banksync",
        "question": "How does BankSync transaction matching work?",
        "expected_sources": ["lib-php-src-Accounting-BankSync-README.md"],
    },
    {
        "id": "reconciliation",
        "question": "What is the bank reconciliation API flow?",
        "expected_sources": [
            "apps-manager-src-containers-accounting-banking-bank-sync-reconciliation-api-flow.md"
        ],
    },
]


def calculate_recall(question: str, expected_sources: list, k: int = DEFAULT_K) -> dict:
    """Calculate recall for a single query."""
    documents = retrieve_documents(question, top_k=k)
    
    if not documents:
        return {
            "question": question,
            "expected": len(expected_sources),
            "found": 0,
            "recall": 0.0,
        }
    
    # Get retrieved source files
    retrieved_sources = set(
        doc.metadata.get("source_file", "") for doc in documents
    )
    
    # Count how many expected sources were found
    found = sum(1 for src in expected_sources if src in retrieved_sources)
    
    return {
        "question": question,
        "expected": len(expected_sources),
        "found": found,
        "retrieved_sources": list(retrieved_sources),
        "recall": found / len(expected_sources) if expected_sources else 0.0,
    }


def run_evaluation(test_cases=None, k: int = DEFAULT_K) -> dict:
    if test_cases is None:
        test_cases = TEST_CASES
    
    print("=" * 40)
    print("Recall Evaluation")
    print("=" * 40)
    
    results = []
    total_expected = 0
    total_found = 0
    
    for i, tc in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {tc['id']}")
        result = calculate_recall(tc["question"], tc["expected_sources"], k)
        result["test_id"] = tc["id"]
        results.append(result)
        
        total_expected += result["expected"]
        total_found += result["found"]
        
        status = "✅" if result["recall"] >= 1.0 else "⚠️" if result["recall"] >= 0.5 else "❌"
        print(f"    {status} {result['recall']:.0%} ({result['found']}/{result['expected']} expected docs found)")
    
    avg_recall = sum(r["recall"] for r in results) / len(results)
    
    print("\n" + "=" * 40)
    print(f"Average Recall: {avg_recall:.1%}")
    
    return {"average_recall": avg_recall, "results": results}


if __name__ == "__main__":
    run_evaluation()

