"""RAG Generation"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from .config import LLM_MODEL, LLM_TEMPERATURE, DEFAULT_TOP_K, validate_config
from .retrieval import retrieve_documents


def format_context(documents: list) -> str:
    """Format document chunks into context for the LLM."""
    if not documents:
        return "No relevant documents found."
    
    parts = []
    for i, doc in enumerate(documents, 1):
        source = doc.metadata.get("source_file", "Unknown")
        doc_type = doc.metadata.get("doc_type", "Unknown")
        category = doc.metadata.get("category", "")
        subcategory = doc.metadata.get("subcategory", "")
        
        meta_parts = [f"Source: {source}", f"Type: {doc_type}"]
        if category:
            meta_parts.append(f"Category: {category}")
        if subcategory:
            meta_parts.append(f"Subcategory: {subcategory}")
        
        parts.append(f"[Document {i}] {' | '.join(meta_parts)}\n{doc.page_content}")
    
    return "\n\n---\n\n".join(parts)


def format_sources(documents: list) -> list:
    """Format sources used to generate the answer."""
    sources = []
    for doc in documents:
        source = {
            "file": doc.metadata.get("source_file", "Unknown"),
            "doc_type": doc.metadata.get("doc_type", "Unknown"),
        }
        if doc.metadata.get("category"):
            source["category"] = doc.metadata["category"]
        if doc.metadata.get("subcategory"):
            source["subcategory"] = doc.metadata["subcategory"]
        if doc.metadata.get("keywords"):
            source["keywords"] = doc.metadata["keywords"]
        sources.append(source)
    return sources


# STRICT RAG PROMPT - No LLM hallucination, if the context doesn't contain the answer, say "I don't know"
RAG_PROMPT = """You are a helpful assistant answering questions from company documentation.

Guidelines:
- Base your answer on the context below
- If the question uses shorthand or partial terms, infer what they likely mean from context
- If you find related information, share it even if it doesn't exactly match the question wording
- Only say "I don't know" if the context has NO relevant information at all

Context:
{context}

Question: {question}

Answer:"""


def create_chain():
    """Create the RAG chain"""
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT)
    llm = ChatOpenAI(model=LLM_MODEL, temperature=LLM_TEMPERATURE)
    return prompt | llm | StrOutputParser()


def generate_answer(question: str, top_k: int = DEFAULT_TOP_K) -> dict:
    """Generate an answer using RAG with auto-detected filters."""
    validate_config()
    documents = retrieve_documents(question, top_k)
    
    if not documents:
        return {"answer": "No relevant documents found.", "sources": []}
    
    context = format_context(documents)
    chain = create_chain()
    answer = chain.invoke({"context": context, "question": question})
    
    return {"answer": answer, "sources": format_sources(documents)}

