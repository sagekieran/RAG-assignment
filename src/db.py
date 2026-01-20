"""Shared MongoDB connection and vector store utilities."""

from pymongo import MongoClient
from langchain_openai import OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch

from .config import MONGO_DB_URL, DB_NAME, COLLECTION_NAME, INDEX_NAME, EMBEDDING_MODEL


def get_client():
    """Get MongoDB client."""
    return MongoClient(MONGO_DB_URL)


def get_collection(client=None):
    """Get the documents collection."""
    if client is None:
        client = get_client()
    return client[DB_NAME][COLLECTION_NAME]


def get_embeddings():
    """Get OpenAI embeddings model."""
    return OpenAIEmbeddings(model=EMBEDDING_MODEL)


def get_vector_store(client=None):
    """Get vector store for similarity search."""
    if client is None:
        client = get_client()
    collection = get_collection(client)
    return MongoDBAtlasVectorSearch(
        collection=collection,
        embedding=get_embeddings(),
        index_name=INDEX_NAME
    ), client


def setup_collection(client=None):
    """Setup collection, clearing existing data if present."""
    if client is None:
        client = get_client()
    db = client[DB_NAME]
    
    if COLLECTION_NAME in db.list_collection_names():
        db[COLLECTION_NAME].delete_many({})
        print(f"Cleared {COLLECTION_NAME}")
    else:
        db.create_collection(COLLECTION_NAME)
        print(f"Created {COLLECTION_NAME}")
    
    return client, db[COLLECTION_NAME]


def create_vector_store_from_docs(collection, chunks: list):
    """Create vector store from document chunks."""
    print(f"\nCreating embeddings for {len(chunks)} chunks...")
    
    vector_store = MongoDBAtlasVectorSearch.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection=collection,
        index_name=INDEX_NAME
    )
    print("Stored in MongoDB")
    return vector_store

