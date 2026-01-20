"""Filter Detection Evaluation - Measures: Does auto-filter detect correct metadata?"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.retrieval import auto_detect_filters

# Deterministic test cases for filter detection

# Test cases: query -> expected filters
TEST_CASES = [
    # API docs detection
    {"id": "api_auth", "query": "How does API authentication work?", "expected": {"doc_type": "api_docs"}},
    {"id": "endpoint", "query": "What endpoints are available?", "expected": {"doc_type": "api_docs"}},
    {"id": "oauth", "query": "Explain the OAuth flow", "expected": {"doc_type": "api_docs"}},
    
    # Architecture detection
    {"id": "arch", "query": "What is the system architecture?", "expected": {"doc_type": "architecture"}},
    {"id": "design", "query": "How is the infrastructure designed?", "expected": {"doc_type": "architecture"}},
    
    # SOP detection
    {"id": "procedure", "query": "What is the deployment procedure?", "expected": {"doc_type": "sop"}},
    {"id": "workflow", "query": "What's the workflow for releases?", "expected": {"doc_type": "sop"}},
    
    # Onboarding detection
    {"id": "onboard", "query": "How do I get started as a new developer?", "expected": {"doc_type": "onboarding"}},
    {"id": "setup", "query": "Where's the onboarding setup guide?", "expected": {"doc_type": "onboarding"}},
    
    # Department detection
    {"id": "eng_deploy", "query": "How do engineers deploy code?", "expected": {"department": "engineering"}},
    {"id": "devops", "query": "What's the kubernetes setup?", "expected": {"department": "devops"}},
    {"id": "product", "query": "What features are on the roadmap?", "expected": {"department": "product"}},
    
    # No filter expected (generic queries)
    {"id": "generic1", "query": "What is ephemeral?", "expected": {}},
    {"id": "generic2", "query": "Tell me about the company", "expected": {}},
]


def evaluate_filter_detection(test_cases=None) -> dict:
    if test_cases is None:
        test_cases = TEST_CASES
    
    print("=" * 40)
    print("Filter Detection Evaluation")
    print("=" * 40)
    
    results = []
    correct = 0
    
    for i, tc in enumerate(test_cases, 1):
        detected = auto_detect_filters(tc["query"])
        expected = tc["expected"]
        
        # Check if detected matches expected
        match = True
        for key, value in expected.items():
            if detected.get(key) != value:
                match = False
                break
        # Also check no extra filters detected when expecting empty
        if not expected and detected:
            match = False
        
        if match:
            correct += 1
            status = "✅"
        else:
            status = "❌"
        
        print(f"[{i}/{len(test_cases)}] {tc['id']}")
        print(f"    Query: {tc['query'][:50]}...")
        print(f"    Expected: {expected}")
        print(f"    Detected: {detected}")
        print(f"    {status}")
        
        results.append({
            "test_id": tc["id"],
            "query": tc["query"],
            "expected": expected,
            "detected": detected,
            "correct": match,
        })
    
    accuracy = correct / len(results)
    
    print("\n" + "=" * 40)
    print(f"Accuracy: {accuracy:.1%} ({correct}/{len(results)})")
    
    return {"accuracy": accuracy, "correct": correct, "total": len(results), "results": results}


def run_evaluation():
    return evaluate_filter_detection()


if __name__ == "__main__":
    run_evaluation()

