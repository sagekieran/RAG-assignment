"""Run all evaluations and display summary."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evals.precision import run_evaluation as run_precision
from evals.recall import run_evaluation as run_recall
from evals.groundedness import run_evaluation as run_groundedness
from evals.filter_detection import run_evaluation as run_filters


def run_all_evals():
    print("\n" + "=" * 50)
    print("🧪 RAG PIPELINE EVALUATION SUITE")
    print("=" * 50)
    
    results = {}
    
    # Run precision eval
    print("\n")
    precision_result = run_precision()
    results["precision"] = precision_result["average_precision"]
    
    # Run recall eval
    print("\n")
    recall_result = run_recall()
    results["recall"] = recall_result["average_recall"]
    
    # Run groundedness eval
    print("\n")
    groundedness_result = run_groundedness()
    results["groundedness"] = groundedness_result["groundedness_rate"]
    
    # Run filter detection eval
    print("\n")
    filter_result = run_filters()
    results["filter_detection"] = filter_result["accuracy"]
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 EVALUATION SUMMARY")
    print("=" * 50)
    print()
    print(f"  {'Metric':<25} {'Score':>10}")
    print(f"  {'-' * 25} {'-' * 10}")
    print(f"  {'Precision (retrieval)':<25} {results['precision']:>9.1%}")
    print(f"  {'Recall (retrieval)':<25} {results['recall']:>9.1%}")
    print(f"  {'Groundedness (generation)':<25} {results['groundedness']:>9.1%}")
    print(f"  {'Filter Detection':<25} {results['filter_detection']:>9.1%}")
    print()
    
    # Overall assessment
    avg_score = sum(results.values()) / len(results)
    print(f"  {'Overall Average':<25} {avg_score:>9.1%}")
    print()
    
    if avg_score >= 0.9:
        status = "🎉 Excellent!"
    elif avg_score >= 0.8:
        status = "✅ Good"
    elif avg_score >= 0.7:
        status = "⚠️  Needs improvement"
    else:
        status = "❌ Significant issues"
    
    print(f"  Status: {status}")
    print("=" * 50 + "\n")
    
    return results


if __name__ == "__main__":
    run_all_evals()

