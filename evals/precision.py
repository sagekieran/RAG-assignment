"""Precision Evaluation - Measures: Relevant / Retrieved"""

import os
import sys

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import validate_config
from src.retrieval import retrieve_documents

JUDGE_MODEL = "gpt-4o-mini"
DEFAULT_K = 5

# LLM-as-Judge prompt for relevance assessment, tells us if retrieval is relevant to the question

JUDGE_PROMPT = """Determine if this document is relevant to the question.

RELEVANT = contains info that helps answer the question
NOT_RELEVANT = no useful info for the question

Question: {question}

Document:
{document}

Respond with ONLY "RELEVANT" or "NOT_RELEVANT"."""

TEST_CASES = [
    {"id": "oauth", "question": "How does the OAuth2 authorization code flow work?"},
    {"id": "banksync", "question": "How does the BankSync transaction matching work?"},
    {"id": "reconciliation", "question": "What are the bank reconciliation API endpoints?"},
]


def create_judge():
    prompt = ChatPromptTemplate.from_template(JUDGE_PROMPT)
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    return prompt | llm | StrOutputParser()


def judge_relevance(judge, question: str, document: str) -> bool:
    response = judge.invoke({"question": question, "document": document})
    return "RELEVANT" in response.upper() and "NOT_RELEVANT" not in response.upper()


def calculate_precision(question: str, k: int = DEFAULT_K) -> dict:
    documents = retrieve_documents(question, top_k=k) # Retrieve the documents from the vector store
    
    if not documents:
        return {"question": question, "k": k, "relevant": 0, "precision": 0.0}
    
    judge = create_judge()

    # Judge the relevance of the documents
    relevant = sum(1 for doc in documents if judge_relevance(judge, question, doc.page_content)) 

    return {
        "question": question,
        "k": k,
        "retrieved": len(documents),
        "relevant": relevant,
        "precision": relevant / len(documents),
    }


def run_evaluation(test_cases=None, k: int = DEFAULT_K) -> dict:
    if test_cases is None:
        test_cases = TEST_CASES
    
    print("=" * 40)
    print("Precision Evaluation")
    print("=" * 40)
    
    results = []
    total_relevant = 0
    total_retrieved = 0
    
    for i, tc in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {tc['id']}")
        result = calculate_precision(tc["question"], k)
        result["test_id"] = tc["id"]
        results.append(result)
        
        total_relevant += result["relevant"]
        total_retrieved += result.get("retrieved", 0)
        
        status = "✅" if result["precision"] >= 0.6 else "⚠️" if result["precision"] >= 0.4 else "❌"
        print(f"    {status} {result['precision']:.0%}")
    
    avg_precision = sum(r["precision"] for r in results) / len(results)
    
    print("\n" + "=" * 40)
    print(f"Average Precision: {avg_precision:.1%}")
    
    return {"average_precision": avg_precision, "results": results}
