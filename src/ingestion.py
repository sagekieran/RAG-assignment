"""Document Ingestion Pipeline"""

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from .config import (
    DB_NAME, COLLECTION_NAME, INDEX_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP, SEPARATORS, DOCUMENTS_DIR,
    DOC_TYPE_PATTERNS, DEPARTMENT_PATTERNS, CODE_INDICATORS, validate_config,
)
from .db import setup_collection, create_vector_store_from_docs

# Helper functions for loading and chunking documents

def load_markdown(file_path: Path) -> list:
    """Simple markdown loader - just reads the file."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return [Document(page_content=content, metadata={"source": str(file_path)})]


def load_pdf(file_path: Path) -> list:
    """Load PDF using pypdf with error tolerance."""
    docs = []
    try:
        reader = PdfReader(str(file_path), strict=False)
        for i, page in enumerate(reader.pages):
            try:
                text = page.extract_text()
                if text and text.strip():
                    docs.append(Document(
                        page_content=text,
                        metadata={"source": str(file_path), "page": i}
                    ))
            except Exception as page_err:
                print(f"    Page {i} error: {page_err}")
                continue
    except Exception as e:
        print(f"    PDF read error: {e}")
    return docs


def load_text(file_path: Path) -> list:
    """Simple text loader."""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    return [Document(page_content=content, metadata={"source": str(file_path)})]


def load_docx(file_path: Path) -> list:
    """Load Word document (.docx)."""
    from docx import Document as DocxDocument  # type: ignore
    doc = DocxDocument(str(file_path))
    text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return [Document(page_content=text, metadata={"source": str(file_path)})]


def load_doc(file_path: Path) -> list:
    """Load old Word document (.doc) using macOS textutil."""
    import subprocess
    import tempfile
    
    # Convert .doc to .txt using textutil (macOS)
    with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as tmp:
        tmp_path = tmp.name
    
    try:
        subprocess.run(
            ['textutil', '-convert', 'txt', '-output', tmp_path, str(file_path)],
            check=True, capture_output=True
        )
        with open(tmp_path, 'r', encoding='utf-8') as f:
            text = f.read()
        return [Document(page_content=text, metadata={"source": str(file_path)})]
    except Exception as e:
        print(f"    textutil error: {e}")
        return []
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def load_json(file_path: Path) -> list:
    """Load JSON file and extract structured content with metadata."""
    import json
    
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Check if this is a structured article JSON (with Article body, Category, etc.)
    if isinstance(data, dict) and "Article body" in data:
        # Extract the main content
        title = data.get("Article title", "")
        body = data.get("Article body", "")
        text = f"{title}\n\n{body}" if title else body
        
        # Extract metadata fields
        category = data.get("Category", "")
        subcategory = data.get("Subcategory", "")
        keywords_raw = data.get("Keywords", "")
        
        # Clean up subcategory (handle NaN, null, None, float NaN)
        if not isinstance(subcategory, str) or subcategory in ("NaN", "null", ""):
            subcategory = ""
        
        # Parse keywords into a list
        if isinstance(keywords_raw, str) and keywords_raw:
            keywords = [kw.strip().lower() for kw in keywords_raw.split(",") if kw.strip()]
        else:
            keywords = []
        
        return [Document(
            page_content=text,
            metadata={
                "source": str(file_path),
                "category": category.lower() if isinstance(category, str) and category else "",
                "subcategory": subcategory.lower() if subcategory else "",
                "keywords": keywords,
            }
        )]
    else:
        # Fallback: convert generic JSON to formatted string
        text = json.dumps(data, indent=2, ensure_ascii=False)
        return [Document(page_content=text, metadata={"source": str(file_path)})]

def detect_doc_type(text: str, filename: str) -> str:
    # Detect the document type from the text
    text_lower = (text + " " + filename).lower()
    for doc_type, keywords in DOC_TYPE_PATTERNS.items():
        if any(kw in text_lower for kw in keywords):
            return doc_type
    return "general"


def detect_department(text: str) -> str:
    # Detect the department from the text
    text_lower = text.lower()
    for dept, keywords in DEPARTMENT_PATTERNS.items():
        if any(kw in text_lower for kw in keywords):
            return dept
    return "general"


def detect_has_code(text: str) -> bool:
    # Detect if the text contains code
    return any(ind in text for ind in CODE_INDICATORS)


# Main functions for loading and chunking documents

def load_documents(documents_dir: Path = DOCUMENTS_DIR) -> list:
    all_documents = []
    if not documents_dir.exists():
        documents_dir.mkdir(parents=True, exist_ok=True)
        return all_documents
    
    files = []
    for ext in [".pdf", ".md", ".txt", ".docx", ".doc", ".json"]:
        files.extend(documents_dir.glob(f"**/*{ext}"))
    
    print(f"Found {len(files)} documents")
    
    for file_path in files:
        print(f"  Loading: {file_path.name}")
        try: # Load the document based on the file extension
            suffix = file_path.suffix.lower()
            if suffix == ".md":
                docs = load_markdown(file_path)
            elif suffix == ".pdf":
                docs = load_pdf(file_path)
            elif suffix == ".txt":
                docs = load_text(file_path)
            elif suffix == ".docx":
                docs = load_docx(file_path)
            elif suffix == ".doc":
                docs = load_doc(file_path)
            elif suffix == ".json":
                docs = load_json(file_path)
            else:
                continue
            
            if docs: # If the document was loaded successfully, add the metadata and the document to the list of all documents
                for doc in docs:
                    doc.metadata["source_file"] = file_path.name # Add the source file name to the document metadata
                all_documents.extend(docs)
                print(f"    Loaded {len(docs)} sections")
            else:
                print(f"    No content extracted")
        except Exception as e:
            print(f"    Error: {e}")
    return all_documents


def extract_metadata(text: str, source_file: str, chunk_index: int = 0, existing_metadata: dict | None = None) -> dict:
    """Extract metadata from text, preserving any existing metadata from structured sources."""
    metadata = {
        "source_file": source_file,
        "chunk_index": chunk_index,
        "doc_type": detect_doc_type(text, source_file),
        "department": detect_department(text),
        "has_code": detect_has_code(text),
    }
    
    # Preserve structured metadata from JSON files (category, subcategory, keywords)
    if existing_metadata:
        if "category" in existing_metadata:
            metadata["category"] = existing_metadata["category"]
        if "subcategory" in existing_metadata:
            metadata["subcategory"] = existing_metadata["subcategory"]
        if "keywords" in existing_metadata:
            metadata["keywords"] = existing_metadata["keywords"]
    
    return metadata


def chunk_documents(documents: list) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=SEPARATORS
    ) # Create the text splitter
    
    all_chunks = []
    for doc in documents: 
        chunks = splitter.split_documents([doc]) # Split the document into chunks
        source = doc.metadata.get("source_file", "unknown")
        for i, chunk in enumerate(chunks):
            # Pass existing metadata to preserve category, subcategory, keywords from JSON
            chunk.metadata.update(extract_metadata(
                chunk.page_content, source, i, existing_metadata=doc.metadata
            ))
            all_chunks.append(chunk)
    
    print(f"Created {len(all_chunks)} chunks")
    return all_chunks


def print_index_instructions():
    print(f"""
Create Vector Search Index in MongoDB Atlas:
{{
  "fields": [
    {{"type": "vector", "path": "embedding", "numDimensions": 1536, "similarity": "cosine"}},
    {{"type": "filter", "path": "doc_type"}},
    {{"type": "filter", "path": "department"}},
    {{"type": "filter", "path": "has_code"}},
    {{"type": "filter", "path": "category"}},
    {{"type": "filter", "path": "subcategory"}},
    {{"type": "filter", "path": "keywords"}}
  ]
}}
Index name: {INDEX_NAME} | Database: {DB_NAME} | Collection: {COLLECTION_NAME}
""")


def run_ingestion(documents_dir: Path = DOCUMENTS_DIR):
    """Ingestion Pipeline Entry Point"""
    print("=" * 40)
    print("Document Ingestion")
    print("=" * 40)
    
    validate_config()
    documents = load_documents(documents_dir) # Load the documents from the documents directory
    if not documents:
        print(f"No documents found in {documents_dir}")
        return None
    
    chunks = chunk_documents(documents) # Chunk the documents and add the metadata to the chunks
    client, collection = setup_collection()
    
    try:
        vector_store = create_vector_store_from_docs(collection, chunks) # Create the vector store from the document chunks
        print("\n✅ Ingestion complete!")
        print_index_instructions()
        return vector_store
    finally:
        client.close()


if __name__ == "__main__":
    run_ingestion() # Run the ingestion pipeline