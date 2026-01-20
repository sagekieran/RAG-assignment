"""
RAG Pipeline Evaluations

Contains evaluation metrics for measuring retrieval quality:
- Precision: Are retrieved documents relevant? (relevant / retrieved)
- Recall: Did we find all relevant documents? (found / total relevant)
- Groundedness: Is the response supported by retrieved context?
- Filter Detection: Does auto-filter detect correct metadata from queries?
"""

