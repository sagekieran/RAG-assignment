"""Groundedness Evaluation - Measures: Is the response supported by retrieved context?"""

import os
import sys

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import retrieve_documents
from src.generation import format_context
from src.generation import create_chain

JUDGE_MODEL = "gpt-4o-mini"
DEFAULT_K = 5

# LLM-as-Judge prompt for groundedness assessment, tells us if the response is grounded in the context

JUDGE_PROMPT = """Determine if the response is grounded in the provided context.

GROUNDED = All claims in the response are supported by the context
NOT_GROUNDED = Response contains claims not supported by the context (hallucination)

Context:
{context}

Response:
{response}

Respond with ONLY "GROUNDED" or "NOT_GROUNDED"."""

TEST_CASES = [
    {"id": "oauth", "question": "How does the OAuth2 authorization code flow work?"},
    {"id": "banksync", "question": "How does the BankSync transaction matching work?"},
    {"id": "reconciliation", "question": "What are the bank reconciliation API endpoints?"},
]


def create_judge():
    prompt = ChatPromptTemplate.from_template(JUDGE_PROMPT)
    llm = ChatOpenAI(model=JUDGE_MODEL, temperature=0)
    return prompt | llm | StrOutputParser()


def judge_groundedness(judge, context: str, response: str) -> bool:
    result = judge.invoke({"context": context, "response": response})
    return "GROUNDED" in result.upper() and "NOT_GROUNDED" not in result.upper()


def calculate_groundedness(question: str, k: int = DEFAULT_K) -> dict:
    documents = retrieve_documents(question, top_k=k)
    
    if not documents:
        return {"question": question, "grounded": False, "reason": "no docs retrieved"}
    
    context = format_context(documents)
    chain = create_chain()
    response = chain.invoke({"context": context, "question": question})
    
    judge = create_judge()
    grounded = judge_groundedness(judge, context, response) # Judge the groundedness of the response
    
    return {
        "question": question,
        "response": response[:200] + "..." if len(response) > 200 else response,
        "grounded": grounded,
    }


def run_evaluation(test_cases=None, k: int = DEFAULT_K) -> dict:
    if test_cases is None:
        test_cases = TEST_CASES
    
    print("=" * 40)
    print("Groundedness Evaluation")
    print("=" * 40)
    
    results = []
    grounded_count = 0
    
    for i, tc in enumerate(test_cases, 1):
        print(f"[{i}/{len(test_cases)}] {tc['id']}")
        result = calculate_groundedness(tc["question"], k)
        result["test_id"] = tc["id"]
        results.append(result)
        
        if result["grounded"]:
            grounded_count += 1
        
        status = "✅" if result["grounded"] else "❌"
        print(f"    {status} {'Grounded' if result['grounded'] else 'Not grounded'}")
    
    groundedness_rate = grounded_count / len(results)
    
    print("\n" + "=" * 40)
    print(f"Groundedness Rate: {groundedness_rate:.1%}")
    
    return {"groundedness_rate": groundedness_rate, "results": results}


if __name__ == "__main__":
    run_evaluation()

