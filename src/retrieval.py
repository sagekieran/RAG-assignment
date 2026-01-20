"""Retrieval with Metadata Filtering"""

from .config import (
    DEFAULT_TOP_K, validate_config,
    DOC_TYPE_PATTERNS, DEPARTMENT_PATTERNS, CODE_INDICATORS,
)
from .db import get_vector_store


def auto_detect_filters(query: str) -> dict:
    """Automatically detect filters from query using config patterns."""
    query_lower = query.lower()
    filters = {}
    
    # Detect doc_type from query
    for doc_type, keywords in DOC_TYPE_PATTERNS.items():
        if any(kw in query_lower for kw in keywords):
            filters["doc_type"] = doc_type
            break
    
    # Detect department from query
    for dept, keywords in DEPARTMENT_PATTERNS.items():
        if any(kw in query_lower for kw in keywords):
            filters["department"] = dept
            break
    
    # Detect if asking for code
    code_keywords = ["code", "example", "implement", "how to", "snippet", "function", "class"]
    if any(kw in query_lower for kw in code_keywords):
        # Check if any code indicators are mentioned
        if any(ind.lower() in query_lower for ind in CODE_INDICATORS[:10]):
            filters["has_code"] = True
    
    return filters


def retrieve_documents(query: str, top_k: int = DEFAULT_TOP_K) -> list:
    """Retrieve documents with auto-detected filters from query."""
    validate_config()
    vector_store, client = get_vector_store()
    filters = auto_detect_filters(query)
    
    try:
        if filters:
            return vector_store.similarity_search(query=query, k=top_k, pre_filter=filters)
        return vector_store.similarity_search(query=query, k=top_k)
    finally:
        client.close()

