#!/usr/bin/env python3
"""
Simple CLI demo for the RAG pipeline.

Usage:
    python demo.py                 # Show help
    python demo.py "your question" # Ask a question
    python demo.py --ingest        # Ingest documents
    python demo.py --eval          # Run all evaluations
"""

import warnings
warnings.filterwarnings("ignore", message=".*Pydantic V1.*") # Ignore Pydantic V1 warnings for demo

import argparse


def main():
    """Main RAG Entry Point"""
    parser = argparse.ArgumentParser(description="Company RAG Demo")
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--ingest", action="store_true", help="Run ingestion")
    parser.add_argument("--eval", action="store_true", help="Run all evaluations")
    args = parser.parse_args()

    if args.ingest:
        from src.ingestion import run_ingestion
        run_ingestion()
        return

    if args.eval:
        from evals.run_all import run_all_evals
        run_all_evals()
        return

    from src.generation import generate_answer

    if args.question:
        print(f"\n📝 Question: {args.question}\n") # Print the question

        result = generate_answer(args.question) # Generate the answer to the question
        
        print(f"💬 Answer:\n{result['answer']}\n") # Print the answer to the question
        print("📚 Sources:")
        for s in result["sources"]:
            print(f"  • {s['file']} ({s['doc_type']})") # Print the sources that were used to generate the answer
    else:
        print("Please try again with a question.")


if __name__ == "__main__":
    main()
